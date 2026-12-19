"""The timetable: when the ship is in each piece of a route, for a given departure.

Sailing time of a piece = length_km / speed_kmh (EURIS calspeed_up, the ship always
sails upstream from Rotterdam). Each lock adds lock_cycle_h + that lock's queue time,
which is drawn once per scenario and published in lock_queues.csv. An intermediate
port adds port_dwell_h. None of this depends on the cargo, which is what lets
Challenge 1 be solved without knowing the load (spec 3.2).

A LEG ends at every PORT piece. Family A has one leg (Rotterdam -> Duisburg); family B
has three (Rotterdam -> Duisburg -> Mannheim -> Karlsruhe).

Challenge 1 target (dmin_cm) covers RIVER pieces only (uncapped). Canal, weir-pool
and tidal pieces have a published constant equivalent depth (route_pieces.equiv_depth_cm);
the depth the scorer checks the ship against in Challenge 2 is
    effective_depth(leg) = min(dmin_cm(leg), leg_constant(leg)).
"""
import numpy as np
import pandas as pd
from .constants import COST, SLOTS


def departure_time(t0, slot: int) -> pd.Timestamp:
    return pd.Timestamp(t0) + pd.Timedelta(hours=(int(slot) - SLOTS["centre"]) * SLOTS["step_h"])


def itinerary(pieces: pd.DataFrame, departure, lock_queue_h: dict | None = None) -> pd.DataFrame:
    """pieces: the rows of route_pieces.csv for ONE route, any order (sorted by 'order').
    lock_queue_h: {lock_name: queue hours} for this scenario.
    Returns one row per piece with t_enter / t_exit (pandas Timestamps) and leg."""
    lock_queue_h = lock_queue_h or {}
    t = pd.Timestamp(departure)
    leg = 1
    out = []
    for _, p in pieces.sort_values("order").iterrows():
        t_enter = t
        if p["kind"] == "PORT":
            dwell = float(p.get("dwell_h") or 0.0)
            out.append(dict(order=p["order"], leg=leg, kind="PORT", piece=p["piece"], port=p["port"],
                            segment_id=None, equiv_depth_cm=np.nan, t_enter=t_enter,
                            t_exit=t_enter + pd.Timedelta(hours=dwell), lock_h=0.0))
            t = t_enter + pd.Timedelta(hours=dwell)
            leg += 1
            continue
        sail_h = float(p["length_km"]) / float(p["speed_kmh"])
        locks = [x for x in str(p.get("locks") or "").split(";") if x and x != "nan"]
        lock_h = sum(COST["lock_cycle_h"] + float(lock_queue_h.get(l, 0.0)) for l in locks)
        t_exit = t_enter + pd.Timedelta(hours=sail_h + lock_h)
        out.append(dict(order=p["order"], leg=leg, kind=p["kind"], piece=p["piece"], port=None,
                        segment_id=p.get("segment_id") if isinstance(p.get("segment_id"), str) else None,
                        equiv_depth_cm=p.get("equiv_depth_cm", np.nan),
                        t_enter=t_enter, t_exit=t_exit, lock_h=lock_h))
        t = t_exit
    return pd.DataFrame(out)


def port_arrivals(itin: pd.DataFrame) -> dict:
    ports = itin[itin["kind"] == "PORT"]
    return dict(zip(ports["port"], ports["t_enter"]))


def voyage_hours(itin: pd.DataFrame, departure) -> float:
    """Departure to arrival at the final port (sailing + locks + queues + dwell)."""
    last = itin[itin["kind"] == "PORT"]["t_enter"].max()
    return (last - pd.Timestamp(departure)).total_seconds() / 3600.0


def dmin_by_leg(itin: pd.DataFrame, depth: pd.DataFrame) -> dict:
    """Challenge 1 truth: min over the places on each leg of available depth at the
    hours the ship is there. depth: hourly DataFrame, one column per segment_id, index
    = hour start (value at h covers [h, h+1)). Constant pieces use equiv_depth_cm.
    Returns {leg: dmin_cm}, NaN if any needed hour is missing."""
    res = {}
    idx0 = depth.index[0]
    arr = depth.to_numpy()
    col = {c: i for i, c in enumerate(depth.columns)}
    for leg, g in itin[itin["kind"] != "PORT"].groupby("leg"):
        m = np.inf
        for _, p in g.iterrows():
            if p["segment_id"] and p["kind"] == "RIVER":
                a = int((p["t_enter"].floor("h") - idx0) / pd.Timedelta(hours=1))
                b = int((p["t_exit"].floor("h") - idx0) / pd.Timedelta(hours=1))
                if a < 0 or b >= len(arr):
                    m = np.nan; break
                v = arr[a:b + 1, col[p["segment_id"]]]
                if np.isnan(v).any():
                    m = np.nan; break
                m = min(m, float(v.min()))
            else:
                m = min(m, float(p["equiv_depth_cm"]))
        res[int(leg)] = m
    return res


def leg_constants(pieces: pd.DataFrame) -> dict:
    """{leg: min equiv_depth_cm over the leg's non-river pieces} for ONE route (inf if none)."""
    out, leg = {}, 1
    for _, p in pieces.sort_values("order").iterrows():
        if p["kind"] == "PORT":
            out.setdefault(leg, np.inf); leg += 1; continue
        if p["kind"] != "RIVER" and pd.notna(p.get("equiv_depth_cm")):
            out[leg] = min(out.get(leg, np.inf), float(p["equiv_depth_cm"]))
        else:
            out.setdefault(leg, np.inf)
    return out


def timetable(pieces: pd.DataFrame, t0, lock_queue_h: dict | None = None) -> pd.DataFrame:
    """Every (route, slot, piece) of one scenario with t_enter / t_exit. pieces: route_pieces.csv
    rows for the scenario's routes. Offsets from departure do not depend on the slot, so each
    route's itinerary is built once and shifted."""
    frames = []
    ref = pd.Timestamp("2000-01-01")
    n = SLOTS["n"]
    shifts = np.array([(departure_time(t0, k) - ref).value for k in range(n)], dtype="int64")
    for rid, P in pieces.groupby("route_id"):
        base = itinerary(P, ref, lock_queue_h)
        base = base[base.kind != "PORT"].reset_index(drop=True)
        m = len(base)
        f = base.loc[np.tile(np.arange(m), n)].reset_index(drop=True)
        sh = np.repeat(shifts, m)
        f["t_enter"] = pd.to_datetime(base.t_enter.to_numpy().astype("int64")[np.tile(np.arange(m), n)] + sh)
        f["t_exit"] = pd.to_datetime(base.t_exit.to_numpy().astype("int64")[np.tile(np.arange(m), n)] + sh)
        f["route_id"] = rid
        f["departure_slot"] = np.repeat(np.arange(n), m)
        frames.append(f)
    cols = ["route_id", "departure_slot", "leg", "order", "kind", "segment_id", "equiv_depth_cm", "t_enter", "t_exit", "lock_h"]
    return pd.concat(frames, ignore_index=True)[cols]
