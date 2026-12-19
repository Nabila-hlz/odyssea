"""Validators for the three submission files. The organiser scorer calls the same
functions: a file that fails here is not scored."""
import numpy as np
import pandas as pd
from .constants import SLOTS, QCOLS
from . import stowage


def _finite(df, cols):
    return [f"{c}: non-numeric, NaN or infinite values" for c in cols
            if not pd.api.types.is_numeric_dtype(df[c]) or not np.isfinite(df[c].to_numpy(float)).all()]


def expected_forecast_keys(env) -> pd.DataFrame:
    rows = []
    for sid, s in env._s.iterrows():
        nlegs = len(s["ports"].split(";"))
        for r in s["routes"].split(";"):
            for k in range(SLOTS["n"]):
                for leg in range(1, nlegs + 1):
                    rows.append((sid, r, k, leg))
    return pd.DataFrame(rows, columns=["scenario_id", "route_id", "departure_slot", "leg"])


def validate_forecast(f: pd.DataFrame, env) -> list:
    need = ["scenario_id", "route_id", "departure_slot", "leg", *QCOLS]
    miss = [c for c in need if c not in f.columns]
    if miss:
        return [f"forecast.csv missing columns {miss}"]
    errs = _finite(f, ["departure_slot", "leg", *QCOLS])
    if errs:
        return errs
    key = ["scenario_id", "route_id", "departure_slot", "leg"]
    if f.duplicated(key).any():
        errs.append(f"forecast.csv has {int(f.duplicated(key).sum())} duplicated rows")
    exp = expected_forecast_keys(env)
    m = exp.merge(f[key].assign(_x=1), on=key, how="outer")
    if m["_x"].isna().any():
        errs.append(f"forecast.csv missing {int(m['_x'].isna().sum())} required rows, e.g. {m[m['_x'].isna()].iloc[0][key].tolist()}")
    extra = len(f) - len(f.merge(exp, on=key))
    if extra > 0:
        errs.append(f"forecast.csv has {extra} rows for unknown scenario/route/slot/leg")
    for lo, hi in zip(QCOLS[:-1], QCOLS[1:]):
        if (f[lo] > f[hi] + 1e-9).any():
            errs.append(f"{lo} must be <= {hi} (quantiles may not cross)")
    if ((f[list(QCOLS)] < -500) | (f[list(QCOLS)] > 2000)).any().any():
        errs.append("forecast values outside [-500, 2000] cm")
    return errs


def validate_decision(d: pd.DataFrame, env) -> list:
    need = ["scenario_id", "route_id", "departure_slot"]
    miss = [c for c in need if c not in d.columns]
    if miss:
        return [f"decision.csv missing columns {miss}"]
    errs = _finite(d, ["departure_slot"])
    if errs:
        return errs
    if d["scenario_id"].duplicated().any():
        errs.append("decision.csv: more than one row for a scenario")
    got, want = set(d["scenario_id"]), set(env._s.index)
    if want - got:
        errs.append(f"decision.csv missing {len(want - got)} scenarios")
    if got - want:
        errs.append(f"decision.csv has unknown scenarios {sorted(got - want)[:3]}")
    for _, r in d[d["scenario_id"].isin(want)].iterrows():
        if r["route_id"] not in env.routes(r["scenario_id"]):
            errs.append(f"{r['scenario_id']}: route {r['route_id']} does not exist for this scenario")
        if not (0 <= r["departure_slot"] < SLOTS["n"]) or r["departure_slot"] % 1:
            errs.append(f"{r['scenario_id']}: departure_slot must be an integer 0..24")
    return errs


def validate_loadplan(lp: pd.DataFrame, d: pd.DataFrame, env) -> list:
    need = ["scenario_id", "container_id", "slot_row", "slot_tier"]
    miss = [c for c in need if c not in lp.columns]
    if miss:
        return [f"loadplan.csv missing columns {miss}"]
    errs = []
    if set(lp["scenario_id"]) - set(env._s.index):
        errs.append("loadplan.csv has unknown scenarios")
    for sid, g in lp.groupby("scenario_id"):
        if sid not in env._s.index:
            continue
        e, _ = stowage.check(g[["container_id", "slot_row", "slot_tier"]], env.manifest(sid), env.ports(sid))
        errs += [f"{sid}: {x}" for x in e]
    return errs
