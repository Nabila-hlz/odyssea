"""Env: load a competition split, build any itinerary, validate and score submissions.

    env = Env("data", split="train")
    env.evaluate(decision, loadplan, forecast)      # uses train/labels_*.csv

Organisers score the test split the same way, pointing truth_dir at the private truth.
"""
import json, pathlib
import numpy as np
import pandas as pd
from .constants import SHIP, COST, SLOTS
from . import itinerary as itn, stowage, metrics
from .validate import validate_forecast, validate_decision, validate_loadplan


class Env:
    def __init__(self, data_dir, split="train", truth_dir=None):
        self.root = pathlib.Path(data_dir)
        self.split = split
        d = self.root / split
        self.scenarios = pd.read_csv(d / "scenarios.csv", parse_dates=["issue_time", "t0"])
        self.manifests = pd.read_csv(d / "manifests.csv", parse_dates=["deadline"])
        self.lock_queues = pd.read_csv(d / "lock_queues.csv")
        self.pieces = pd.read_csv(self.root / "reference/route_pieces.csv")
        tdir = pathlib.Path(truth_dir) if truth_dir else d
        self.truth_dmin = pd.read_csv(tdir / "labels_dmin.csv") if (tdir / "labels_dmin.csv").exists() else None
        self.best_value = (pd.read_csv(tdir / "labels_best_value.csv").set_index("scenario_id")["best_possible_value_eur"]
                           if (tdir / "labels_best_value.csv").exists() else None)
        self._s = self.scenarios.set_index("scenario_id")
        self._q = {sid: dict(zip(g["lock_name"], g["queue_h"])) for sid, g in self.lock_queues.groupby("scenario_id")}

    def subset(self, scenario_ids):
        """A copy restricted to some scenarios (quick experiments on part of TRAIN)."""
        import copy
        e = copy.copy(self)
        ids = set(scenario_ids)
        e.scenarios = self.scenarios[self.scenarios.scenario_id.isin(ids)].reset_index(drop=True)
        e._s = e.scenarios.set_index("scenario_id")
        if self.truth_dmin is not None:
            e.truth_dmin = self.truth_dmin[self.truth_dmin.scenario_id.isin(ids)]
        return e

    # ---------------------------------------------------------------- lookups
    def scenario(self, sid):
        return self._s.loc[sid]

    def routes(self, sid):
        return self._s.loc[sid, "routes"].split(";")

    def ports(self, sid):
        return self._s.loc[sid, "ports"].split(";")

    def manifest(self, sid):
        return self.manifests[self.manifests["scenario_id"] == sid]

    def timetable(self, sid):
        """all routes x 25 slots x pieces of one scenario, with the hours the ship is there"""
        s = self._s.loc[sid]
        P = self.pieces[self.pieces["route_id"].isin(s["routes"].split(";"))]
        return itn.timetable(P, s["t0"], self._q.get(sid, {})).assign(scenario_id=sid)

    def leg_constants(self, route_id):
        return itn.leg_constants(self.pieces[self.pieces["route_id"] == route_id])

    def min_time_cost(self, sid):
        """T*: the smallest ship-time + quay-slot cost over all routes and slots of a scenario"""
        s = self._s.loc[sid]; best = np.inf
        for rid in s["routes"].split(";"):
            it = self.itinerary(sid, rid, SLOTS["centre"])
            base = itn.voyage_hours(it, itn.departure_time(s["t0"], SLOTS["centre"]))
            for k in range(SLOTS["n"]):
                best = min(best, COST["c_t_eur_per_h"] * base + COST["c_b_eur_per_h"] * abs(k - SLOTS["centre"]) * SLOTS["step_h"])
        return best

    def itinerary(self, sid, route_id, slot):
        dep = itn.departure_time(self._s.loc[sid, "t0"], slot)
        return itn.itinerary(self.pieces[self.pieces["route_id"] == route_id], dep, self._q.get(sid, {}))

    # ---------------------------------------------------------------- scoring
    def validate(self, forecast=None, decision=None, loadplan=None):
        errs = []
        if forecast is not None:
            errs += validate_forecast(forecast, self)
        if decision is not None:
            errs += validate_decision(decision, self)
        if decision is not None and loadplan is not None and not errs:
            errs += validate_loadplan(loadplan, decision, self)
        return errs

    def evaluate(self, decision=None, loadplan=None, forecast=None, strict=True):
        if self.truth_dmin is None:
            raise RuntimeError("no truth available for this split (test truth is organiser-only)")
        errs = self.validate(forecast, decision, loadplan)
        if errs and strict:
            raise ValueError(f"submission invalid ({len(errs)} problems), first: {errs[:5]}")
        out = {}
        if forecast is not None:
            out["c1"] = metrics.score_c1(forecast, self.truth_dmin)
        if decision is not None:
            rows = []
            tr = self.truth_dmin.set_index(["scenario_id", "route_id", "departure_slot", "leg"])["dmin_cm"]
            lp_all = loadplan if loadplan is not None else pd.DataFrame(columns=["scenario_id", "container_id", "slot_row", "slot_tier"])
            for _, d in decision.iterrows():
                sid, rid, slot = d["scenario_id"], d["route_id"], int(d["departure_slot"])
                s = self._s.loc[sid]; ports = self.ports(sid)
                man = self.manifest(sid)
                lp = lp_all[lp_all["scenario_id"] == sid][["container_id", "slot_row", "slot_tier"]]
                _, st = stowage.check(lp, man, ports)
                it = self.itinerary(sid, rid, slot)
                dep = itn.departure_time(s["t0"], slot)
                lc = self.leg_constants(rid)
                dmin = {leg: min(float(tr.loc[(sid, rid, slot, leg)]), lc[leg]) for leg in st["legs"]}
                loaded = man[man["container_id"].isin(lp["container_id"])]
                c = metrics.cost_j(departure=dep, t0=s["t0"], voyage_h=itn.voyage_hours(it, dep),
                                   port_arrival=itn.port_arrivals(it), legs_state=st["legs"], dmin_true=dmin,
                                   ports=ports, loaded=loaded, best_value=float(self.best_value.loc[sid]),
                                   rehandles=st["rehandles"])
                V = float(self.best_value.loc[sid])
                c["J_ranked"] = c["J"] - c["grounding"] + (COST["grounding_kappa"] * V if c["failed_leg"] else 0.0)
                c["min_time_cost"] = self.min_time_cost(sid)
                c["normalised_cost"] = metrics.normalised_cost(c["J_ranked"], c["min_time_cost"], V)
                c.update(scenario_id=sid, route_id=rid, departure_slot=slot,
                         carried_mass_t=float(loaded["mass_t"].sum()),
                         min_true_clearance_cm=min(dmin[l] - st["legs"][l]["draught_cm"] - SHIP["safety_margin_cm"] for l in st["legs"]))
                rows.append(c)
            per = pd.DataFrame(rows)
            out["c2_per_scenario"] = per
            out["c2"] = dict(score=float(per["normalised_cost"].mean()), mean_J=float(per["J"].mean()),
                             n_failed=int(per["failed_leg"].notna().sum()),
                             **{f"mean_{k}": float(per[k].mean()) for k in
                                ("ship_time", "quay_slot", "late", "rehandle", "opportunity", "grounding")})
        return out
