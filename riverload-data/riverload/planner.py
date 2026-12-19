"""A simple, valid load planner -- the "greedy cargo pick" of the spec's baseline B3,
shipped to every team so nobody spends the first six hours on stowage bookkeeping.

    pick = greedy_select(manifest, ports, caps_t)        # which boxes
    plan = stow(pick, ports)                              # where (satisfies R1-R4, avoids R5)

It is deliberately not optimal: it picks by value per tonne and balances greedily.
Teams that solve selection + stowage properly (ILP / CP-SAT) will beat it.
"""
import numpy as np
import pandas as pd
from .constants import SHIP
from .ship import slot_table

N_SLOTS = SHIP["n_bays"] * SHIP["n_across"] * SHIP["n_tiers"]


def greedy_select(manifest: pd.DataFrame, ports: list, caps_t: list) -> pd.DataFrame:
    """caps_t[k] = max cargo mass on leg k+1 (all boxes for ports k.. are aboard then).
    Picks by value per tonne, respecting slot count and every leg's cap."""
    dens = (manifest["value_eur"] / manifest["mass_t"]).to_numpy()
    order = np.argsort(-dens, kind="stable")
    mass = manifest["mass_t"].to_numpy(); rank = manifest["port"].map({p: i for i, p in enumerate(ports)}).to_numpy()
    caps = np.asarray(caps_t, float); load = np.zeros(len(ports)); take = np.zeros(len(manifest), bool); n = 0
    for i in order:
        if n >= N_SLOTS:
            break
        k = rank[i]
        if (load[: k + 1] + mass[i] <= caps[: k + 1] + 1e-9).all():
            load[: k + 1] += mass[i]; take[i] = True; n += 1
    return manifest[take]


def _stacks(boxes: pd.DataFrame):
    """Heaviest first into the emptiest stack with room: every new box is no heavier
    than anything below it (R2) and stacks stay under the weight limit (R3)."""
    stacks = []
    need = int(np.ceil(len(boxes) / SHIP["n_tiers"]))
    stacks = [[] for _ in range(max(need, 0))]
    for _, b in boxes.sort_values("mass_t", ascending=False).iterrows():
        cand = [s for s in stacks if len(s) < SHIP["n_tiers"] and sum(x["mass_t"] for x in s) + b["mass_t"] <= SHIP["stack_limit_t"]]
        if not cand:
            stacks.append([]); cand = [stacks[-1]]
        min(cand, key=len).append(b)
    return [s for s in stacks if s]


def stow(selected: pd.DataFrame, ports: list) -> pd.DataFrame:
    """Place boxes: one port per stack (so R5 never triggers), later ports placed first,
    each stack put in the free row that keeps that port's moment closest to zero --
    which keeps every leg balanced (R4). Boxes that do not fit are left on the quay."""
    rows = slot_table().set_index("slot_row")["x_m"]
    free = list(rows.index)
    out = []
    for port in reversed(ports):
        moment = 0.0
        for st in sorted(_stacks(selected[selected["port"] == port]), key=lambda s: -sum(b["mass_t"] for b in s)):
            if not free:
                break
            w = sum(b["mass_t"] for b in st)
            r = min(free, key=lambda rr: (abs(moment + w * rows[rr]), abs(rows[rr])))
            free.remove(r); moment += w * rows[r]
            for tier, b in enumerate(st, start=1):
                out.append(dict(container_id=b["container_id"], slot_row=int(r), slot_tier=tier))
    return pd.DataFrame(out, columns=["container_id", "slot_row", "slot_tier"]).astype({"slot_row": "int64", "slot_tier": "int64"})
