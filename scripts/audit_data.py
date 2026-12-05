"""Data audit: re-checks every step from the raw files to the CV folds.
Writes reports/data_audit.json. Fails loudly (assert) on anything that would be an error;
records, but does not change, things we only disclose.
Needs rawdata/aligned_2024/listings.csv (Kaggle download) for the raw-file checks;
without it, those checks are skipped and the processed-table checks still run.
Run: .venv/bin/python scripts/audit_data.py
"""
from pathlib import Path
import hashlib, json
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'rawdata/aligned_2024'
SEED = 5420
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
A = {}

# ---- 1. Raw files ---------------------------------------------------------------
expected = json.loads((RAW / 'sources.json').read_text())['file_sha256']
for f in ['b19013_LA_tracts.json', 'b15003_LA_tracts.json', 'listings.csv']:
    p = RAW / f
    if p.exists():
        assert sha(p) == expected[f], f'hash mismatch: {f}'
A['raw_hashes_match'] = True
if (RAW / 'listings.csv').exists():
    r = pd.read_csv(RAW / 'listings.csv', dtype=str, keep_default_na=False)
    num = lambda c: pd.to_numeric(r[c].replace('', np.nan), errors='coerce')
    unparsable = {c: int(((r[c] != '') & num(c).isna()).sum())
                  for c in ['price', 'bathrooms', 'bedrooms', 'beds', 'accommodates', 'minimum_nights', 'latitude', 'longitude']}
    assert sum(unparsable.values()) == 0, unparsable
    assert r.id.is_unique
    A['raw'] = {'rows': len(r), 'ids_unique': True, 'price_empty_in_source': int((r.price == '').sum()),
                'unparsable_numeric_values': 0}

# ---- 2. ACS ----------------------------------------------------------------------
inc = pd.DataFrame(json.loads((RAW / 'b19013_LA_tracts.json').read_text()))
edu = pd.DataFrame(json.loads((RAW / 'b15003_LA_tracts.json').read_text()))
cols = [f'B15003_E{i:03}' for i in range(2, 26)]
parts = edu[cols].apply(pd.to_numeric).sum(axis=1)
assert (parts == pd.to_numeric(edu.B15003_E001)).all(), 'B15003 categories do not sum to total'
iv = pd.to_numeric(inc.B19013_E001)
A['acs'] = {'tracts': len(inc), 'education_categories_sum_to_total': True,
            'income_suppressed_tracts(-666666666)': int((iv == -666666666).sum()),
            'income_topcoded_250001_tracts': int((iv == 250001).sum())}

# ---- 3. Processed table ---------------------------------------------------------
d = pd.read_csv(ROOT / 'processed/aligned_2024/airbnb_acs_2024.csv', dtype={'GEOID': str})
m = json.loads((ROOT / 'processed/aligned_2024/manifest.json').read_text())
assert d.listing_id.is_unique and len(d) == m['analysis_rows']
assert d.GEOID.str.len().eq(11).all() and d.GEOID.str.startswith('06037').all()
assert d.listed_price.between(10, 9998.99).all()
assert not (d[['bathrooms', 'bedrooms', 'beds']] >= 50).any().any()
assert d.tract_bachelors_or_higher_pct.between(0, 100).all() and (d.tract_median_household_income > 0).all()
k = ['host_group', 'latitude', 'longitude', 'room_type', 'accommodates', 'bedrooms', 'listed_price']
hs = d.groupby('host_group').size()
A['processed'] = {
    'rows': len(d), 'hosts': int(d.host_group.nunique()), 'tracts': int(d.GEOID.nunique()),
    'funnel': m['funnel'],
    'identical_listings_same_host (kept; same host so same fold)': int(d.duplicated(k).sum()),
    'identical_listings_different_host (possible relisting; disclosed)':
        int(d.duplicated(k[1:6]).sum() - d.duplicated(k[:6]).sum()),
    'entire_home_with_0_bathrooms (kept)': int(((d.room_type == 'Entire home/apt') & (d.bathrooms == 0)).sum()),
    'rows_in_topcoded_income_tracts': int((d.tract_median_household_income == 250001).sum()),
    'prices_9000_to_9998 (kept; rule fixed before results)': int(d.listed_price.between(9000, 9998.99).sum()),
    'minimum_nights_over_365': int((d.minimum_nights > 365).sum()),
    'largest_host_listings': int(hs.max()), 'share_rows_hosts_50plus': round(float(hs[hs >= 50].sum() / len(d)), 3)}

# ---- 4. Split and folds ----------------------------------------------------------
th = set(pd.read_csv(ROOT / 'reports/baseline_checkpoint/test_hosts.csv').host_group)
te = d.host_group.isin(th)
tr = d[~te].reset_index(drop=True)
folds = list(GroupKFold(5, shuffle=True, random_state=SEED).split(tr, groups=tr.host_group))
overlap = sum(len(set(tr.host_group.iloc[a]) & set(tr.host_group.iloc[b])) for a, b in folds)
assert overlap == 0
A['split'] = {'test_hosts': len(th), 'test_rows': int(te.sum()), 'test_row_share': round(float(te.mean()), 3),
              'host_overlap_train_test': 0, 'host_overlap_across_cv_folds': 0,
              'mean_log_price_train': round(float(np.log(d[~te].listed_price).mean()), 3),
              'mean_log_price_test': round(float(np.log(d[te].listed_price).mean()), 3),
              'largest_host_in_test': bool(hs.idxmax() in th)}

out = ROOT / 'reports/data_audit.json'
out.write_text(json.dumps(A, indent=2))
print(json.dumps(A, indent=2))
print('ALL CHECKS PASSED')
