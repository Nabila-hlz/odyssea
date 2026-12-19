# Hackathon Solutions — Riverload (C1 & C2) + Breast Cancer AI Challenge (Stage 1 & 2)

This repository contains our solutions for a multi-challenge hackathon covering **four tasks**:
two river-forecasting/optimization challenges and one two-stage medical imaging + survival
prediction challenge. All notebooks run offline and produce valid submissions.

---

## Challenges at a glance

| # | Challenge | Type | Notebook |
|---|-----------|------|----------|
| 1 | Riverload — Forecast the River (C1) | Quantile regression | `riverload.ipynb` |
| 2 | Riverload — Load the Ship (C2) | Forecasting + optimization | `c2notebook6319.ipynb` |
| 3 | Breast Cancer AI — Stage 1: Detection | Image classification + segmentation | `final_notebook.ipynb` |
| 4 | Breast Cancer AI — Stage 2: Evolution | Survival analysis | `stage2_refactored.ipynb`, `final_notebook.ipynb` |

---

## 1. Riverload — Challenge 1: Forecast the River (C1)

**Task:** Predict minimum water depth (`dmin_cm`) quantiles (q05, q10, q25, q50) per
(scenario, route, departure slot, leg) for inland shipping on the Rhine.

**Approach**
- **Baseline:** persistence forecast + quantile calibration, binned by leg, departure hour,
  and base depth, to correct systematic bias.
- **Improved model:** LightGBM quantile regression (one model per quantile) with grouped
  5-fold cross-validation by scenario. Features are scenario metadata (family, origin, ports,
  routes, container counts). Quantiles are sorted post-hoc to prevent crossing.
- **Validation:** offline evaluation with the organisers' exact pinball scorer
  (`riverload.Env.evaluate`).

**Key file:** `riverload.ipynb` → writes `lgbm_v3.csv`

---

## 2. Riverload — Challenge 2: Load the Ship (C2)

**Task:** Given the depth forecast, choose the departure slot and route and decide which
containers to load, maximizing cargo value while avoiding groundings.

**Approach**
- **Forecast:** calibrated quantile forecast from C1, blended with the LightGBM forecast where
  available; conservative `min(lgbm, ours)` on low-water scenarios.
- **Decision:** grid search over planning quantile (`q05`/`q10`/`q25`) and safety buffer
  (0–45 cm), tuned on a held-out validation subset with a grounding constraint
  (≤2% of scenarios may ground).
- **Validation:** official C2 scorer (`env.evaluate(decision, loadplan)`), rule validation via
  `env.validate`, and quay-mass-loaded diagnostics.

**Key file:** `c2notebook6319.ipynb` → writes `submission.csv`

---

## 3. Breast Cancer AI Challenge — Stage 1: Detection

**Task:** Classify ultrasound images (normal / benign / malignant) and segment lesions
(RLE-encoded masks).

**Approach**
- **Architecture:** ResNet34 encoder (ImageNet-pretrained via torchvision, no download at
  inference) + U-Net decoder + classification head, trained on the provided training images only.
- **Inference:** per-image prediction with horizontal-flip test-time augmentation; probability
  shrink (10%) for calibration; minimum lesion area filter (0.5% of image); empty masks encoded
  as a single space (Kaggle-safe).
- **Outputs:** `S1_{image_id}_{class}` probabilities and `S1_{image_id}_mask` RLE strings.

**Key file:** `final_notebook.ipynb` (Stage 1 cells)

---

## 4. Breast Cancer AI Challenge — Stage 2: Evolution (Survival)

**Task:** Predict a risk score and 3-year / 5-year survival probabilities from clinical
variables and gene-expression ranks.

**Approach**
- **Risk model:** ridge-penalised Cox proportional hazards (numpy/scipy only) with L2
  regularization, fitted on clinical features + PCA components of top-variance / supervised-
  screened genes. Feature selection and PCA are refitted inside each site-grouped CV fold.
- **Survival calibration:** cross-fitted logistic calibrator with inverse-probability-of-
  censoring weights (IPCW); falls back to Breslow Cox survival if calibration does not improve
  Brier score. Enforces monotonicity (5y survival ≤ 3y survival).
- **Validation:** per-fold and pooled Harrell C, IPCW Brier, time-dependent AUROC at 3 and 5
  years, constant-KM no-skill reference.

**Key files:** `stage2_refactored.ipynb` (full pipeline), `final_notebook.ipynb` (integration)

---


---

## Running the notebooks

All notebooks are designed for **offline execution** (Kaggle or local) and discover data
automatically.

### Riverload (C1 & C2)
1. Attach the Riverload competition dataset (Kaggle *Add Input*), or set `DATA` to your local
   `riverload-data/` folder.
2. The notebooks locate the data via glob and read `sample_submission.csv` to detect C1 vs C2.
3. Run top to bottom. Output: `submission.csv` (C2) or `lgbm_v3.csv` (C1).

If the data-discovery cell fails, it prints the actual `/kaggle/input` tree so you can see the
real path, then raises a clear error. See the fallback logic in the first cell.

### Breast Cancer AI Challenge
1. Attach the competition data bundle and the dataset containing `s1_model.pt`.
2. `find_bundle_dirs()` resolves train/test paths via `BUNDLE_INFO.json` or a glob fallback.
3. Run top to bottom. Output: `submission.csv`.

Each notebook runs sanity checks (row-id alignment, no missing values, rule validation) before
writing the submission.

---

## Results summary (offline validation)

| Challenge | Metric | Result |
|---|---|---|
| Riverload C1 | Pinball (calibrated forecast, 2020–21 holdout) | 12.38 cm |
| Riverload C1 | LightGBM CV pinball (q05/q10/q25/q50) | 13.34 / 19.94 / 35.57 / 49.31 cm |
| Riverload C2 | Tuned score (80-scenario validation subset) | 0.189, 1 grounding |
| Breast Cancer Stage 2 | Harrell C (site-grouped CV, DSS) | reported in notebook (vs. 0.609 LightGBM reference) |
| Breast Cancer Stage 2 | IPCW Brier / AUROC at 3y & 5y | reported in notebook |

---

## Notes

- **No external data** was used for the river challenges (per competition rules).
  ImageNet-pretrained ResNet34 weights are loaded from torchvision's local cache or the attached
  weights file; nothing is downloaded at inference.
- **No competition data is redistributed** in this repository. Notebooks contain only code and
  documentation.
- The `riverload` package and `to_kaggle.py` referenced in notebooks are part of the official
  competition data bundle and are **not** included here.
- All random seeds are fixed (`SEED = 2026` / `random_state=42`) for reproducibility.

---

## License

Code in this repository is released under the MIT License. Competition datasets remain subject
to their original licenses (see the official data descriptions; Riverload data is CC BY 4.0
with attributions to PEGELONLINE, Rijkswaterstaat, GDWS, CCNR, EURIS, UNECE AGN, and PLATINA3).
