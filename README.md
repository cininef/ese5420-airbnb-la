# Do Neighbourhood Income and Education Improve Airbnb Price Prediction in Los Angeles?

Code and data for our ESE 5420 final project (Chengyun Fan, Hazel Wang).
Video: https://youtu.be/cw1ttPtE-pc

**Question.** How much do census-tract income and education (American Community Survey, ACS) lower the error of predicting the log nightly price of an Airbnb listing, beyond its property and location features, and does the answer depend on the model (ridge, kNN, random forest)?

## Contents

| Path | What it is |
|---|---|
| `processed/aligned_2024/airbnb_acs_2024.csv` | Analysis table: 37,039 listings joined to their tract's ACS income and education. Everything below starts from this file. |
| `processed/aligned_2024/manifest.json` | How the table was built: row counts at each cleaning step (Table 1), price rule, file checksums. |
| `rawdata/aligned_2024/` | ACS tables B19013 (income) and B15003 (education) for LA County tracts, source URLs and checksums. |
| `geodata/` | 2020 census tract boundaries for LA County (TIGER/Line), used to place listings in tracts. |
| `scripts/common.py` | Shared by every model: the frozen test split, the 5 host-grouped CV folds, preprocessing and the paired host bootstrap. |
| `scripts/prepare_aligned_2024.py` | Raw listings + ACS + tracts → the analysis table. |
| `scripts/audit_data.py` | Re-checks raw files, table and folds; writes `reports/data_audit.json`. |
| `scripts/baseline_checkpoint.py` | Freezes the test split and fits the baselines (room-type mean, ridge with and without ACS). |
| `notebooks/01_data_eda_baseline.ipynb` | Data checks, exploratory analysis and baselines (Chengyun). |
| `notebooks/02_random_forest.ipynb` | Nested CV of ridge, kNN and random forest with and without ACS, tract-grouped checks, and the one-time test scoring (Hazel). |
| `scripts/analysis_complete.py` | Test intervals, MAE, the influential-host check, errors by room type, the forest without coordinates, paired gains. |
| `scripts/paper_figures.py` | Figures 1–3 of the paper, written to `figures/`. |
| `reports/` | The result files behind every number in the paper (JSON). |
| `figures/` | Figures 1–3 as they appear in the paper. |

## Data

- **Airbnb listings:** Inside Airbnb, Los Angeles, scraped 4 September 2024, downloaded from [Kaggle](https://www.kaggle.com/datasets/oscarbatiz/los-angeles-airbnb-listings) (file `listings.csv`, licence CC BY-SA 4.0). The raw file is not included because it contains host names; the analysis table above is derived from it.
- **ACS 2020–2024 5-year estimates**, tract level: median household income (B19013) and share of adults 25+ with a bachelor's degree or higher (B15003). U.S. Census Bureau, public domain. Released 29 January 2026, so the comparison is retrospective.
- **TIGER/Line 2020 census tracts**, LA County. U.S. Census Bureau, public domain.

## How to reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run from the repository root, in this order:

1. *(Optional)* `python scripts/prepare_aligned_2024.py` rebuilds the analysis table. Only needed to check Table 1; it needs `listings.csv` from Kaggle in `rawdata/aligned_2024/`.
2. `python scripts/baseline_checkpoint.py` freezes the test split (20% of hosts, seed 5420) and the 5 CV folds, and fits the baselines.
3. Run `notebooks/01_data_eda_baseline.ipynb`.
4. Run `notebooks/02_random_forest.ipynb`. This tunes all models by nested CV on the training hosts, locks the settings, and scores the test set once.
5. `python scripts/analysis_complete.py test tract nocoord cvgain gaindiff cvdiff` (the nested-CV stages are the slow part; the four forest runs alone took about 10 minutes on a laptop).
6. `python scripts/paper_figures.py` writes Figures 1–3 to `figures/`.

All randomness uses seed 5420. The test hosts are never used for tuning or model choice.

## Where each result in the paper comes from

| Paper | Code | Result file |
|---|---|---|
| Table 1 (sample construction) | `prepare_aligned_2024.py` | `processed/aligned_2024/manifest.json` |
| Figure 1 (EDA, training hosts) | `paper_figures.py` | `figures/fig_eda.png` |
| Table 2, room-type mean | `baseline_checkpoint.py` | `reports/baseline_checkpoint/results.json` |
| Table 2, host-grouped nested CV | `analysis_complete.py cvgain nocoord` | `cv_acs_gains.json`, `no_coords_cv.json` |
| Table 2, tract-grouped columns | `analysis_complete.py tract` | `tract_spread.json` |
| CV model differences (Section 6) | `analysis_complete.py cvdiff` | `cv_model_differences.json` |
| Table 3, Figure 2, influential host | `analysis_complete.py test` | `test_diagnostics.json` |
| Figure 3 (ACS gains, CV and test) | `analysis_complete.py`, `paper_figures.py` | `cv_acs_gains.json`, `test_diagnostics.json` |
| Ridge gain minus forest/kNN gain on test | `analysis_complete.py gaindiff` | `test_gain_differences.json` |
| Table 4 (errors by room type) | `analysis_complete.py test` | `test_diagnostics.json` |

Result files without a folder are in `reports/analysis_complete/`.

## Design rules

- 20% of hosts are held out as the test set and scored once, after every setting was locked.
- Imputation, scaling and encoding are fitted inside each training fold only.
- Folds are grouped by host, so no host appears on both sides of a split; tract-grouped folds are a sensitivity check.
- Differences between models are computed on the same resampled hosts (paired host bootstrap, 2,000 resamples).
