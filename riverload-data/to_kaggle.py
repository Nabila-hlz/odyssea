"""Convert the RIVERLOAD three-file submission into the two Kaggle submission files.

    python to_kaggle.py <data_dir> <dir with forecast.csv / decision.csv / loadplan.csv> <out_dir>

writes  <out_dir>/submission_c1.csv   id, dmin_q05_cm, dmin_q10_cm, dmin_q25_cm, dmin_q50_cm   (Challenge 1)
        <out_dir>/submission_c2.csv   id, route_id, departure_slot, slot_row, slot_tier   (Challenge 2)
Either input may be missing; only the matching output is written.
In a notebook:  from to_kaggle import c1_to_kaggle, c2_to_kaggle
"""
import pathlib, sys
import pandas as pd


def c1_to_kaggle(forecast: pd.DataFrame) -> pd.DataFrame:
    f = forecast.copy()
    f["id"] = (f.scenario_id + "_" + f.route_id + "_" + f.departure_slot.astype(int).astype(str)
               + "_" + f.leg.astype(int).astype(str))
    return f[["id", "dmin_q05_cm", "dmin_q10_cm", "dmin_q25_cm", "dmin_q50_cm"]]


def c2_to_kaggle(decision: pd.DataFrame, loadplan: pd.DataFrame, manifests: pd.DataFrame) -> pd.DataFrame:
    """One row per container on the quay; boxes not in the load plan get slot 0, 0 (stay ashore)."""
    d = manifests[["scenario_id", "container_id"]].merge(
        decision[["scenario_id", "route_id", "departure_slot"]], on="scenario_id", how="left")
    if d.route_id.isna().any():
        raise ValueError(f"decision is missing scenarios, e.g. {d[d.route_id.isna()].scenario_id.iloc[0]}")
    d = d.merge(loadplan[["scenario_id", "container_id", "slot_row", "slot_tier"]],
                on=["scenario_id", "container_id"], how="left")
    d[["slot_row", "slot_tier"]] = d[["slot_row", "slot_tier"]].fillna(0).astype(int)
    d["departure_slot"] = d["departure_slot"].astype(int)
    d["id"] = d.scenario_id + "_" + d.container_id
    return d[["id", "route_id", "departure_slot", "slot_row", "slot_tier"]]


if __name__ == "__main__":
    data, src, out = (pathlib.Path(a) for a in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    if (src / "forecast.csv").exists():
        c1_to_kaggle(pd.read_csv(src / "forecast.csv")).to_csv(out / "submission_c1.csv", index=False)
        print("wrote", out / "submission_c1.csv")
    if (src / "decision.csv").exists():
        lp = pd.read_csv(src / "loadplan.csv") if (src / "loadplan.csv").exists() else \
            pd.DataFrame(columns=["scenario_id", "container_id", "slot_row", "slot_tier"])
        c2_to_kaggle(pd.read_csv(src / "decision.csv"), lp,
                     pd.read_csv(data / "test" / "manifests.csv")).to_csv(out / "submission_c2.csv", index=False)
        print("wrote", out / "submission_c2.csv")
