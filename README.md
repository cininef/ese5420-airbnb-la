# Airbnb prices in Los Angeles: do neighbourhood income and education help?

ESE 5420 final project (Chengyun Fan, Hazel Wang). Code and data for the paper.

## Files
| Path | What |
|---|---|
| `notebooks/01_data_eda_baseline.ipynb` | data checks, EDA, baselines (room-type mean, ridge with/without ACS) |
| `notebooks/02_random_forest.ipynb` | nested host-grouped CV of ridge, kNN and random forest with/without ACS; the one-time test run |
| `processed/aligned_2024/airbnb_acs_2024.csv` | analysis table: listings joined to tract ACS income and education |
| `rawdata/aligned_2024/` | ACS tables B19013 and B15003 for LA County tracts, source checksums |
| `geodata/` | 2020 census tract boundaries, LA County (TIGER/Line) |
| `scripts/` | shared split and folds (`common.py`), data preparation, audit, baseline, extra test checks |

## Data
- Inside Airbnb Los Angeles listings, 2024-09-04 snapshot, via [Kaggle](https://www.kaggle.com/datasets/oscarbatiz/los-angeles-airbnb-listings) (CC BY-SA 4.0). The raw `listings.csv` is not included because it contains host names; the analysis table above is.
- American Community Survey 2020–2024 5-year estimates and TIGER/Line tracts (U.S. Census Bureau, public domain).

## Run
```bash
pip install -r requirements.txt
python scripts/baseline_checkpoint.py   # test split (20% of hosts, seed 5420) and baselines
# then run notebooks/01 and notebooks/02 in order
python scripts/analysis_complete.py     # test intervals, MAE, influential host, forest without coordinates
```
`scripts/prepare_aligned_2024.py` rebuilds the analysis table from `listings.csv` (download it from Kaggle into `rawdata/aligned_2024/`).
