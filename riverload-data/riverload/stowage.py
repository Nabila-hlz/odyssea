"""The five stowage rules and the per-leg load state.

  R1 one container per slot, rows 1..48, tiers 1..4, no floating box (tier t needs t-1)
  R2 a container may not sit on a lighter one
  R3 each stack's total weight <= stack_limit_t
  R4 the load must be balanced: |trim| <= trim_limit_cm on EVERY leg (the ship gets
     lighter and re-trims after each port)
  R5 port order: a box for a later port stowed above a box for an earlier port costs
     one extra move (a cost, not a rejection)

R1-R4 violations make the load plan invalid (not scored). R5 is priced in the cost.
"""
import numpy as np
import pandas as pd
from .constants import SHIP
from .ship import trim_cm, draught_cm


def check(loadplan: pd.DataFrame, manifest: pd.DataFrame, ports: list[str]) -> tuple[list[str], dict]:
    """loadplan: container_id, slot_row, slot_tier for ONE scenario.
    manifest: that scenario's quay (container_id, port, mass_t, ...).
    ports: discharge ports in sailing order.
    Returns (errors, state). state has per-leg mass, trim, draught and rehandles."""
    errs = []
    lp = loadplan.copy()
    if lp.empty:
        state = dict(legs={i + 1: dict(mass_t=0.0, trim_cm=0.0, draught_cm=draught_cm(0)) for i in range(len(ports))},
                     rehandles=0, n_boxes=0)
        return errs, state
    man = manifest.set_index("container_id")
    unknown = set(lp["container_id"]) - set(man.index)
    if unknown:
        errs.append(f"unknown container_id(s): {sorted(unknown)[:5]}")
        return errs, {}
    if lp["container_id"].duplicated().any():
        errs.append(f"container loaded twice: {lp.loc[lp['container_id'].duplicated(), 'container_id'].tolist()[:5]}")
    for c in ("slot_row", "slot_tier"):
        if not np.issubdtype(lp[c].dtype, np.number) or lp[c].isna().any() or (lp[c] % 1 != 0).any():
            errs.append(f"{c} must be whole numbers"); return errs, {}
    lp["slot_row"] = lp["slot_row"].astype(int); lp["slot_tier"] = lp["slot_tier"].astype(int)
    nrows = SHIP["n_bays"] * SHIP["n_across"]
    bad = lp[(lp.slot_row < 1) | (lp.slot_row > nrows) | (lp.slot_tier < 1) | (lp.slot_tier > SHIP["n_tiers"])]
    if len(bad):
        errs.append(f"R1 slot outside the grid (rows 1..{nrows}, tiers 1..{SHIP['n_tiers']}): {bad.container_id.tolist()[:5]}")
        return errs, {}
    if lp.duplicated(["slot_row", "slot_tier"]).any():
        errs.append("R1 two containers in the same slot")
    lp = lp.join(man[["port", "mass_t"]], on="container_id")
    port_rank = {p: i for i, p in enumerate(ports)}
    lp["port_rank"] = lp["port"].map(port_rank)
    rehandles = 0
    for row, st in lp.sort_values("slot_tier").groupby("slot_row"):
        tiers = st["slot_tier"].tolist()
        if tiers != list(range(1, len(tiers) + 1)):
            errs.append(f"R1 floating container in row {row} (tiers {tiers})")
        m = st["mass_t"].to_numpy()
        if (np.diff(m) > 1e-9).any():
            errs.append(f"R2 heavier container on a lighter one in row {row}")
        if m.sum() > SHIP["stack_limit_t"] + 1e-9:
            errs.append(f"R3 row {row} weighs {m.sum():.1f} t > {SHIP['stack_limit_t']} t")
        pr = st["port_rank"].to_numpy()
        for k in range(1, len(pr)):  # a box blocks if any box below it leaves earlier
            if pr[:k].min() < pr[k]:
                rehandles += 1
    legs = {}
    for i in range(len(ports)):
        on = lp[lp["port_rank"] >= i]
        tr = trim_cm(on["mass_t"], on["slot_row"])
        legs[i + 1] = dict(mass_t=float(on["mass_t"].sum()), trim_cm=tr,
                           draught_cm=draught_cm(float(on["mass_t"].sum()), tr))
        if abs(tr) > SHIP["trim_limit_cm"] + 1e-9:
            errs.append(f"R4 leg {i+1} trim {tr:.1f} cm exceeds +/-{SHIP['trim_limit_cm']} cm")
        if legs[i + 1]["draught_cm"] > SHIP["max_draught_cm"] + 1e-9:
            errs.append(f"leg {i+1} draught {legs[i+1]['draught_cm']:.1f} cm exceeds the ship's maximum {SHIP['max_draught_cm']} cm")
    return errs, dict(legs=legs, rehandles=rehandles, n_boxes=len(lp),
                      value_by_port=lp.join(man[["value_eur"]], on="container_id").groupby("port")["value_eur"].sum().to_dict())
