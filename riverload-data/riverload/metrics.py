"""The two metrics, exactly as scored.

Challenge 1 -- pinball loss, mean over the four quantiles (0.05, 0.10, 0.25, 0.50) and every
(scenario, route, slot, leg) row, in cm. e = true - predicted:
        loss_q(e) = q*e if e >= 0 else (q-1)*e
For q = 0.05, predicting too HIGH costs 19x more than predicting too low; for q = 0.5 both cost the same.

Challenge 2 -- realised cost J per scenario, EUR:
        J = c_t * voyage_hours                 ship time (sailing, locks, queues, dwell)
          + c_b * |departure - T0| (hours)     booked quay slot
          + sum_i late_penalty_i * hours_late_i  delivered boxes only
          + rehandle * extra_moves             port-order rule R5
          + (best_possible_value - delivered_value)   opportunity loss
          + LAMBDA if draught + margin > true Dmin on ANY leg
If the ship fails on leg k, cargo for ports at or after leg k is not delivered.

Two aggregations are computed (reports/challenge2_cost_sensitivity.md compares them):
  spec     mean J with LAMBDA = 1e6 EUR, and mean J / mean J of B1 (the problematic's score)
  RANKED   normalised cost per scenario, then the mean over scenarios (lower is better, 0 = ideal):
             n_s = (J_s - T*_s) / V_s,   with LAMBDA_s = kappa * V_s
           V_s  = best possible cargo value (organiser, true river),
           T*_s = the smallest ship-time + quay cost of any (route, slot) of the scenario.
           n_s reads as "cost above the unavoidable minimum, as a share of the cargo on offer".
           Each scenario weighs the same, and one failed voyage adds kappa / n_scenarios to the mean.
"""
import numpy as np
import pandas as pd
from .constants import SHIP, COST, QUANTILES, QCOLS


def pinball(truth: pd.Series, pred: pd.Series, q: float) -> np.ndarray:
    e = truth.to_numpy(float) - pred.to_numpy(float)
    return np.where(e >= 0, q * e, (q - 1) * e)


def score_c1(forecast: pd.DataFrame, truth: pd.DataFrame) -> dict:
    key = ["scenario_id", "route_id", "departure_slot", "leg"]
    m = truth.merge(forecast, on=key, how="left", validate="one_to_one")
    if m[list(QCOLS)].isna().any().any():
        raise ValueError("forecast is missing rows the truth has")
    out = {}
    losses = []
    for q, c in zip(QUANTILES, QCOLS):
        l = pinball(m["dmin_cm"], m[c], q)
        losses.append(l.mean())
        out[f"pinball_{c[5:8]}"] = float(l.mean())
        out[f"coverage_{c[5:8]}"] = float((m["dmin_cm"] < m[c]).mean())    # share of truths below the quantile (ideal = q)
    out.update(pinball=float(np.mean(losses)), mae_q50=float(np.abs(m["dmin_cm"] - m[QCOLS[-1]]).mean()), n_rows=len(m))
    return out


def cost_j(*, departure, t0, voyage_h, port_arrival: dict, legs_state: dict, dmin_true: dict,
           ports: list, loaded: pd.DataFrame, best_value: float, rehandles: int) -> dict:
    """loaded: manifest rows of the containers on board (port, value_eur, deadline,
    late_penalty_eur_h). legs_state: stowage.check()['legs']. dmin_true: {leg: cm}."""
    fail_leg = None
    for leg in sorted(legs_state):
        if legs_state[leg]["draught_cm"] + SHIP["safety_margin_cm"] > dmin_true[leg] + 1e-9:
            fail_leg = leg; break
    delivered_ports = ports if fail_leg is None else ports[:fail_leg - 1]
    dl = loaded[loaded["port"].isin(delivered_ports)]
    arr = dl["port"].map(port_arrival)
    late_h = ((arr - pd.to_datetime(dl["deadline"])).dt.total_seconds() / 3600).clip(lower=0)
    parts = dict(
        ship_time=COST["c_t_eur_per_h"] * voyage_h,
        quay_slot=COST["c_b_eur_per_h"] * abs((pd.Timestamp(departure) - pd.Timestamp(t0)).total_seconds() / 3600),
        late=float((late_h * dl["late_penalty_eur_h"]).sum()),
        rehandle=COST["rehandle_eur_per_move"] * rehandles,
        opportunity=float(best_value - dl["value_eur"].sum()),
        grounding=COST["lambda_eur"] if fail_leg else 0.0,
    )
    return dict(J=float(sum(parts.values())), **parts, failed_leg=fail_leg,
                delivered_value=float(dl["value_eur"].sum()), boxes_delivered=len(dl))


def normalised_cost(J_kappa: float, min_time_cost: float, best_value: float) -> float:
    return (J_kappa - min_time_cost) / best_value
