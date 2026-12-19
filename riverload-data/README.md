## Dataset description

Both RIVERLOAD competitions use **the same data**. Only `sample_submission.csv` differs.

Units: water levels and depths in **cm**, discharge in **m³/s**, mass in **tonnes**, money in **EUR**. Times are Central European winter time (UTC+1) all year; each hourly value is labelled with the start of its hour.

```
riverload-data/
├── sample_submission.csv      the exact submission format of THIS competition
├── riverload_starter.ipynb    makes a valid submission in 2 minutes (attach the data, Run all)
├── to_kaggle.py               converts the package's file format into the Kaggle submission format
├── riverload/                 the organisers' Python package (timetables, depth, ship, rules, exact scorers)
├── reference/                 the river network, gauges, ship and cost constants
├── history/                   hourly water data, 2000-01-01 to 2021-12-31
├── train/                     596 scenarios (2015–2021) WITH answers
├── test/                      94 scenarios (2022–2026), inputs only
└── MANIFEST.sha256            a checksum of every file (used by the judges)
```

### `reference/`: the river, the routes, the ship

| File | What is inside |
|---|---|
| `segments.csv` | the 23 river segments, each with its gauge, reference level and guaranteed depth. **Water depth = guaranteed depth + (gauge level − reference level)** |
| `gauges.csv` | the 21 gauges (`G01`–`G21`), their position (Rhine-km) and country |
| `discharge_series.csv` | the 16 discharge series (`Q01`–`Q16`) |
| `routes.csv`, `route_pieces.csv` | the 4 routes (A1, A2, B1, B2) as ordered pieces (river, weir pool, tidal, port) with length, speed, locks, and the fixed depth of the non-river pieces |
| `ship.json`, `ship_slots.csv` | the ship and its 48 stacks with their lever arms |
| `cost_model.json` | every cost constant used in C2 |
| `imputed_hours.csv` | the hours where one gauge's value was filled in (a sensor outage) |

### `history/`: the river's past

* `levels_hourly.parquet`: hourly water levels at the 21 gauges (Dutch gauges from 2015).
* `discharge_hourly.parquet`: hourly discharge of the 16 series.

### `train/`: 596 scenarios with answers

| File | What is inside |
|---|---|
| `scenarios.csv` | one row per scenario: `scenario_id`, `issue_id`, `family` (A or B), `ports` in sailing order, `routes`, `issue_time` (your data stop here), `t0` (booked departure = issue time + 120 h) |
| `manifests.csv` | every container on the quay: `port`, `is_empty`, `mass_t`, `value_eur`, `deadline`, `late_penalty_eur_h` |
| `lock_queues.csv` | waiting time at each lock, per scenario (known in advance) |
| `labels_dmin.csv` | **the C1 answer**: `dmin_cm`, the minimum water depth per (scenario, route, departure slot, leg) |
| `labels_best_value.csv` | **V**, the best cargo value achievable on the true river (used to normalise the C2 score) |

### `test/`: 94 scenarios, no answers

`scenarios.csv`, `manifests.csv`, `lock_queues.csv`, plus the water data **before each issue time**:
`window_levels_hourly.parquet` and `window_discharge_hourly.parquet` (21 days per `issue_id`; the two scenarios of the same day share one window).

### Getting started

```python
import sys; sys.path.insert(0, DATA_DIR)          # the riverload-data folder
from riverload import Env
train = Env(DATA_DIR, "train")
train.timetable("TR-OY4HUB")                       # when the ship is in each piece, for every route and slot
train.evaluate(decision, loadplan, forecast)       # the leaderboard's scorer, on the training set
```

The easiest start: open `riverload_starter.ipynb`, attach the data and click **Run all**.

### Real, declared and hidden

| Real (measured, public sources) | Declared by the organisers | Hidden from you |
|---|---|---|
| water levels, discharge, the waterway network, locks, reference levels (GlW 2022, OLR 2022), guaranteed depths, the vessel class and its dimensions | the depth rule, one derived reference level, the 30 cm safety margin, containers, lock queues, port stops, costs | everything after each test issue time, the test answers, V for the test set, which gauge is which |

### Sources and licence

Water levels and discharge: PEGELONLINE, German Federal Waterways and Shipping Administration (Datenlizenz Deutschland – Zero 2.0); Rijkswaterstaat Waterinfo. Reference levels: GDWS (GlW 2022); Rijkswaterstaat OLR 2022 (Bron: Rijkswaterstaat); CCNR. Waterway network: EURIS Inland Fairway Graph, Zenodo 10.5281/zenodo.17298014 (CC BY 4.0). Vessel: UNECE AGN; PLATINA3 D2.2.

The compiled dataset is shared under **CC BY 4.0** with these attributions. It is not a navigation aid.
