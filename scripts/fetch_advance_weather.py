"""Архив forecast fixed-lead; консервативный as-of bundle, не реанализ."""
import hashlib
import json
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import truststore

truststore.inject_into_ssl()
POINTS={
'DE-LU':(52.52,13.41),'ES':(40.42,-3.70),'PT':(38.72,-9.14),'FR':(48.86,2.35),
'NL':(52.37,4.90),'BE':(50.85,4.35),'AT':(48.21,16.37),'CH':(46.95,7.45),
'PL':(52.23,21.01),'CZ':(50.08,14.44),'SK':(48.15,17.11),'HU':(47.50,19.04),
'RO':(44.43,26.10),'BG':(42.70,23.32),'SI':(46.06,14.51),'HR':(45.81,15.98),
'GR':(37.98,23.73),'IT-North':(45.46,9.19),'DK1':(56.16,10.20),'DK2':(55.68,12.57),
'SE3':(59.33,18.07),'SE4':(55.61,13.00),'NO2':(58.15,8.00),'FI':(60.17,24.94),
'EE':(59.44,24.75),'LT':(54.69,25.28),'RU-EU':(55.76,37.62),'RU-SIB':(56.01,92.87)}
VARIABLES=['temperature_2m','wind_speed_100m','shortwave_radiation','cloud_cover']
OUT=Path('data/advance/weather_all_offsets');OUT.mkdir(parents=True,exist_ok=True)

def fetch_chunk(names,start,end,fields):
    params={'latitude':','.join(str(POINTS[z][0]) for z in names),'longitude':','.join(str(POINTS[z][1]) for z in names),
      'models':'gfs_seamless','start_date':start.strftime('%Y-%m-%d'),'end_date':end.strftime('%Y-%m-%d'),
      'hourly':','.join(fields),'timezone':'GMT','wind_speed_unit':'ms'}
    for attempt in range(8):
        try:response=requests.get('https://previous-runs-api.open-meteo.com/v1/forecast',params=params,timeout=180)
        except requests.RequestException as exc:
            print('Transient network error',type(exc).__name__,flush=True);time.sleep(min(60,10*(attempt+1)));continue
        if response.status_code==429:
            delay=response.headers.get('Retry-After','60')
            wait=min(300,max(60,int(delay) if delay.isdigit() else 60))
            print('Rate limit',wait,flush=True);time.sleep(wait);continue
        response.raise_for_status()
        # Count weighted requests even when the response is malformed.
        weight=len(names)*max(1,((end-start).days+1)/14)*max(1,len(fields)/10)
        time.sleep(max(2,weight*.11))
        try:
            raw=response.json()
            if isinstance(raw,dict):raw=[raw]
            assert len(raw)==len(names)
            return raw
        except (ValueError,AssertionError):
            if len(names)>1:
                mid=len(names)//2
                print('Splitting incomplete response',len(names),flush=True)
                return fetch_chunk(names[:mid],start,end,fields)+fetch_chunk(names[mid:],start,end,fields)
            if attempt==7:raise
    raise RuntimeError('Weather quota unavailable; saved months retained')

def run():
    names=list(POINTS)
    # All supported historical offsets, with conservative as-of latency guard.
    fields=[v+f'_previous_day{k}' for k in range(3,8) for v in VARIABLES]
    fields += [v+'_previous_day2' for v in ['wind_speed_100m','shortwave_radiation']]
    manifest=[]
    for month in pd.date_range('2024-03-01','2026-11-01',freq='MS'):
        start=max(month,pd.Timestamp('2024-03-15'));end=min(month+pd.offsets.MonthEnd(),pd.Timestamp('2026-11-07'))
        path=OUT/(month.strftime('%Y-%m')+'.json')
        raw=None
        if path.exists():
            try:raw=json.loads(path.read_text())
            except ValueError:path.rename(path.with_suffix('.invalid'));raw=None
        if raw is None:
            print('Downloading weather',start.date(),end.date(),flush=True)
            raw=fetch_chunk(names,start,end,fields)
            path.write_text(json.dumps(raw))
        assert len(raw)==len(names),(path,len(raw))
        for zone,item in zip(names,raw):
            df=pd.DataFrame(item['hourly']);df['time']=pd.to_datetime(df.time,utc=True)
            df.to_parquet(OUT/f'{month:%Y-%m}_{zone}.parquet',index=False)
        manifest.append({'month':f'{month:%Y-%m}','start':str(start.date()),'end':str(end.date()),
                         'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'locations':len(names)})
        pd.DataFrame(manifest).to_csv('results/advance/weather_manifest.csv',index=False)
        print('Saved',month.strftime('%Y-%m'),flush=True)
    Path('results/advance/weather_points.json').write_text(json.dumps(POINTS,ensure_ascii=False,indent=2))
    print('Completed weather',flush=True)
if __name__=='__main__':run()
