"""Two small, complete building blocks so a team has a valid submission in minutes:

    fc = persistence_forecast(env, data)            # Challenge 1: forecast.csv
    dec, plan = decide(env, fc)                     # Challenge 2: decision.csv, loadplan.csv (plan on q25 - 15 cm)

Both are weak on purpose (they are the B1-style starting point). Replace the forecast
with a real model, and the decision rule with a real optimiser.
"""
import numpy as np
import pandas as pd
from .constants import SHIP, COST, SLOTS, QUANTILES, QCOLS
from .ship import max_mass_for_depth
from . import planner, stowage

DEFAULT_OFFSETS = {0.05: -92.0, 0.10: -65.0, 0.25: -32.0, 0.50: -9.0}   # TRAIN: quantiles of (true Dmin - today's depth), all horizons



def persistence_forecast(env, data, offsets_cm=None):
    """q50 = today's depth on the leg's river pieces (minimum over them); the lower quantiles are
    q50 + a fixed offset. offsets_cm: {quantile: cm}; default = rough TRAIN values. Calibrate your own."""
    offsets_cm = offsets_cm or DEFAULT_OFFSETS
    rows = []
    for _, sc in env.scenarios.iterrows():
        now = data.depth_from_levels(data.levels(sc.scenario_id, sc.issue_time)).ffill().iloc[-1]
        w = env.timetable(sc.scenario_id)
        riv = w[w.kind == "RIVER"].assign(d=lambda x: x.segment_id.map(now))
        q50 = riv.groupby(["route_id", "departure_slot", "leg"]).d.min()
        for (r, k, l), v in q50.items():
            rows.append((sc.scenario_id, r, int(k), int(l), *[round(min(v, v + offsets_cm[q]), 1) for q in QUANTILES]))
    return pd.DataFrame(rows, columns=["scenario_id", "route_id", "departure_slot", "leg", *QCOLS])


def decide(env, forecast, buffer_cm=15.0, slots=None, plan_col="dmin_q25_cm"):
    """For every scenario: try each route and slot, load greedily up to the forecast quantile
    `plan_col` minus buffer_cm, estimate the cost, keep the cheapest. Returns decision, loadplan."""
    f = forecast.set_index(["scenario_id", "route_id", "departure_slot", "leg"])
    dec, plans = [], []
    for _, sc in env.scenarios.iterrows():
        sid, ports = sc.scenario_id, sc.ports.split(";")
        man = env.manifest(sid); best = None
        for rid in sc.routes.split(";"):
            for k in (slots or range(SLOTS["n"])):
                lc = env.leg_constants(rid)
                caps = [max_mass_for_depth(min(f.loc[(sid, rid, k, l), plan_col] - buffer_cm, lc[l])) for l in range(1, len(ports) + 1)]
                pick = planner.greedy_select(man, ports, caps)
                it = env.itinerary(sid, rid, k)
                arr = dict(zip(it[it.kind == "PORT"].port, it[it.kind == "PORT"].t_enter))
                dep = sc.t0 + pd.Timedelta(hours=(k - SLOTS["centre"]) * SLOTS["step_h"])
                late = ((pick.port.map(arr) - pick.deadline) / pd.Timedelta(hours=1)).clip(lower=0) * pick.late_penalty_eur_h
                j = COST["c_t_eur_per_h"] * (arr[ports[-1]] - dep) / pd.Timedelta(hours=1) \
                    + COST["c_b_eur_per_h"] * abs(k - SLOTS["centre"]) * SLOTS["step_h"] + late.sum() - pick.value_eur.sum()
                if best is None or j < best[0]:
                    best = (j, rid, k, pick, caps)
        _, rid, k, pick, caps = best
        lc = env.leg_constants(rid)
        depth = [min(f.loc[(sid, rid, k, l), plan_col] - buffer_cm, lc[l]) for l in range(1, len(ports) + 1)]
        plan = planner.stow(pick, ports); errs, st = stowage.check(plan, man, ports)
        while len(plan) and (errs or any(st["legs"][l]["draught_cm"] + SHIP["safety_margin_cm"] > depth[l - 1] for l in st["legs"])):
            pick = pick.assign(d=pick.value_eur / pick.mass_t).sort_values("d").iloc[1:].drop(columns="d")
            plan = planner.stow(pick, ports); errs, st = stowage.check(plan, man, ports)
        dec.append(dict(scenario_id=sid, route_id=rid, departure_slot=int(k)))
        plans.append(plan.assign(scenario_id=sid))
    lp = pd.concat(plans)[["scenario_id", "container_id", "slot_row", "slot_tier"]] if plans else pd.DataFrame()
    return pd.DataFrame(dec), lp
