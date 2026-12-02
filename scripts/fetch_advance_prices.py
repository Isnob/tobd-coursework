"""Сохранить исходные ответы и покрытие цен; старые данные не перезаписывает."""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src import models
from src.etl import get

OUT=Path('data/advance');OUT.mkdir(parents=True,exist_ok=True)
rows=[]
for zone in models.ZONES:
    p=OUT/f'{zone}.json';stamp=OUT/f'{zone}_request.json';params={'bzn':zone,'start':'1970-01-01','end':'2026-11-07'}
    if p.exists() and stamp.exists() and json.loads(stamp.read_text())==params:raw=json.loads(p.read_text())
    else:
        print('Downloading',zone,flush=True)
        while True:
            try:
                response=get('https://api.energy-charts.info/price',params);break
            except RuntimeError as exc:
                if '429' not in str(exc):raise
                print('Rate limit; waiting 60 seconds',flush=True);time.sleep(60)
        raw=response.json();p.write_text(json.dumps(raw));stamp.write_text(json.dumps(params))
    ix=pd.to_datetime(raw['unix_seconds'],unit='s',utc=True)
    rows.append({'zone':zone,'first_utc':str(ix.min()),'last_utc':str(ix.max()),'source_intervals':len(ix),
                 'nulls':pd.Series(raw['price']).isna().sum(),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
                 'requested_start':'1970-01-01','requested_end':'2026-11-07'})
    pd.DataFrame(rows).to_csv('results/advance/price_manifest.csv',index=False)
    print(zone,str(ix.min()),str(ix.max()),len(ix),flush=True)
    time.sleep(12)
print('Completed',flush=True)
