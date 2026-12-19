"""Ship physics: the stowage grid, draught and trim. Two formulas:

    trim_cm    = sum(mass_i * x_i) / MCTC                  (x_i: lever arm of the stack, m, + = bow)
    draught_cm = light + mass / TPC + |trim| / 2           (the deepest end of the ship)

The spec wrote mass/(100*TPC); with TPC in tonnes per CENTIMETRE, mass/TPC is already
centimetres -- the 100 was a unit slip, corrected here and in docs.
"""
import numpy as np
import pandas as pd
from .constants import SHIP


def slot_table() -> pd.DataFrame:
    """48 stacks (slot_row 1..48). Row r sits in bay (r-1)//4, bay 0 at the stern.
    x_m is the lever arm from midship, positive towards the bow."""
    rows = []
    nb, na = SHIP["n_bays"], SHIP["n_across"]
    for r in range(1, nb * na + 1):
        bay = (r - 1) // na
        x = (bay - (nb - 1) / 2) * SHIP["bay_pitch_m"]
        rows.append(dict(slot_row=r, bay=bay + 1, across=(r - 1) % na + 1, x_m=round(x, 2),
                         max_tier=SHIP["n_tiers"], stack_limit_t=SHIP["stack_limit_t"]))
    return pd.DataFrame(rows)


SLOT_X = slot_table().set_index("slot_row")["x_m"]


def trim_cm(masses, rows) -> float:
    masses = np.asarray(masses, float)
    if masses.size == 0:
        return 0.0
    x = SLOT_X.reindex(np.asarray(rows)).to_numpy()
    return float((masses * x).sum() / SHIP["mctc_tm_per_cm"])


def draught_cm(total_mass_t: float, trim: float = 0.0) -> float:
    return SHIP["light_draught_cm"] + total_mass_t / SHIP["tpc_t_per_cm"] + abs(trim) / 2.0


def max_mass_for_depth(dmin_cm: float) -> float:
    """Largest cargo mass (t) a perfectly balanced ship can carry through water of
    available depth dmin_cm, keeping the safety margin and the structural max draught."""
    usable = min(dmin_cm - SHIP["safety_margin_cm"], SHIP["max_draught_cm"]) - SHIP["light_draught_cm"]
    return max(0.0, usable * SHIP["tpc_t_per_cm"])
