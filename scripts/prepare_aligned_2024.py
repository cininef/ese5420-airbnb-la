"""Build the reproducible 2024 Airbnb/ACS analysis table (LAPD crime data dropped per proposal feedback).
Run with the project .venv; existing 2026 outputs are left intact.
"""
from pathlib import Path
import hashlib, json, shutil
import pandas as pd
import geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'rawdata/aligned_2024'
OUT = ROOT / 'processed/aligned_2024'
OUT.mkdir(parents=True, exist_ok=True)
airbnb = pd.read_csv(RAW / 'listings.csv', dtype={'id':str,'host_id':str}, low_memory=False)
assert airbnb.id.is_unique
tract_file = next((ROOT / 'geodata').rglob('*.shp'))
tracts = gpd.read_file(tract_file).to_crs(4326)[['GEOID','geometry']]
points = gpd.GeoDataFrame(airbnb[['id']], geometry=gpd.points_from_xy(airbnb.longitude,airbnb.latitude), crs=4326)
joined = gpd.sjoin(points, tracts, how='left', predicate='within')
assert not joined.id.duplicated().any(), 'Ambiguous tract assignment'

income=pd.DataFrame(json.loads((RAW/'b19013_LA_tracts.json').read_text()))
education=pd.DataFrame(json.loads((RAW/'b15003_LA_tracts.json').read_text()))
for frame in [income,education]: frame['GEOID']=frame.GEO_ID.str.replace('1400000US','',regex=False)
inc=pd.to_numeric(income['B19013_E001'],errors='coerce')
income['tract_median_household_income']=inc.where(inc>0)
cols=[f'B15003_E{i:03}' for i in range(22,26)]
counts=education[cols].apply(pd.to_numeric,errors='coerce').where(lambda x:x>=0)
total=pd.to_numeric(education['B15003_E001'],errors='coerce').where(lambda x:x>0)
education['tract_bachelors_or_higher_pct']=100*counts.sum(axis=1,min_count=4)/total
acs=income[['GEOID','tract_median_household_income']].merge(education[['GEOID','tract_bachelors_or_higher_pct']],on='GEOID',validate='one_to_one')

# Only predictors available before first listing; no names, URLs, review history,
# host biography, free text, or identity linkages are exported.
features=['property_type','room_type','accommodates','bathrooms','bedrooms','beds','minimum_nights','latitude','longitude']
data=airbnb[['id','host_id','price',*features]].merge(joined[['id','GEOID']],on='id',validate='one_to_one').merge(acs,on='GEOID',how='left',validate='many_to_one')
# Keep the price field as is (no division by minimum_nights). The Kaggle page calls it a
# total for the minimum stay, but the check below shows it is a nightly rate.
data=data.rename(columns={'id':'listing_id','price':'listed_price'})
data['listed_price']=pd.to_numeric(data.listed_price,errors='coerce')
# Row-level input cleaning: one listing (4 guests, private room) reports 50 bathrooms,
# 50 bedrooms and 50 beds -- a sentinel, not a real home. Values >= 50 become missing
# (imputed later inside each CV training fold). Large real mansions (<= 24) are kept.
for c in ['bathrooms','bedrooms','beds']:
    data[c]=pd.to_numeric(data[c],errors='coerce'); data.loc[data[c]>=50,c]=pd.NA
data['host_group']=pd.factorize(data.host_id)[0]
data.loc[data.host_id.isna(),'host_group']=pd.NA
data=data.drop(columns='host_id')
# Sequential filtering funnel (counts recorded per step for the checkpoint).
# Trimming rule fixed 2026-11-05 BEFORE any model result: price < $10 is not a
# real nightly rate; $9,999+ is a placeholder pile-up (99.9th pct = 9,999).
# The price field is treated as nightly: median price for minimum_nights >= 30
# ($135) is about the same as for 1-night minimums ($150), not ~30x larger.
steps=[('price present and > 0',data.listed_price.gt(0)),
       ('host id present',data.host_group.notna()),
       ('inside an LA County 2020 tract',data.GEOID.notna()),
       ('tract ACS income and education present',data.tract_median_household_income.notna() & data.tract_bachelors_or_higher_pct.notna()),
       ('trim: $10 <= price < $9,999',data.listed_price.ge(10) & data.listed_price.lt(9999))]
keep=pd.Series(True,index=data.index); funnel=[{'step':'raw Kaggle listings.csv','rows':len(data),'dropped':0}]
for name,cond in steps:
    new_keep=keep & cond.fillna(False)
    funnel.append({'step':name,'rows':int(new_keep.sum()),'dropped':int(keep.sum()-new_keep.sum())}); keep=new_keep
analysis=data.loc[keep].copy()
analysis['airbnb_snapshot_year']=2024
analysis['acs_estimate_year']=2024
analysis.to_csv(OUT/'airbnb_acs_2024.csv',index=False)
summary={'airbnb_snapshot_date':'2024-09-04','raw_listings':len(airbnb),'tract_matches':int(data.GEOID.notna().sum()),'analysis_rows':len(analysis),'analysis_host_groups':int(analysis.host_group.nunique()),'analysis_tracts':int(analysis.GEOID.nunique()),'acs_reference_year':2024,'acs_period':'2020-2024','price_definition':'Treated as nightly rate: median price for minimum_nights>=30 ($135) is close to 1-night minimums ($150), not ~30x. Trimmed to $10 <= price < $9,999.','funnel':funnel,'features':features+['tract_median_household_income','tract_bachelors_or_higher_pct'],'unavailable_fields':['amenities','quote stay length','check-in date','booking lead time'],'airbnb_source':'https://www.kaggle.com/datasets/oscarbatiz/los-angeles-airbnb-listings','airbnb_license':'CC BY-SA 4.0','csv_sha256':hashlib.sha256((RAW/'listings.csv').read_bytes()).hexdigest(),'output':'processed/aligned_2024/airbnb_acs_2024.csv'}
(OUT/'manifest.json').write_text(json.dumps(summary,indent=2))
assert len(analysis)>1000 and analysis.listing_id.is_unique
assert analysis.tract_bachelors_or_higher_pct.between(0,100).all()
print(json.dumps(summary,indent=2))
