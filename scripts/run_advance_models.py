"""Два локальных процесса; возобновление по завершённым региональным файлам."""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src import models
from src.advance import SCENARIO_VERSION

R=Path('results/advance');zones=list(models.ZONES)+['RU-EU','RU-SIB']

def run_one(z,period):
    complete=(R/f'cases_{z}_{period}.parquet').exists() and (R/f'history_cases_{z}_{period}.parquet').exists()
    if complete:
        p=R/f'coverage_{z}.csv'
        info=pd.read_csv(p) if p.exists() else pd.DataFrame()
        complete='scenario_version' in info and ((info.period==period)&(info.scenario_version==SCENARIO_VERSION)).any()
    if complete:return z,'cached'
    env=os.environ.copy();env['OMP_NUM_THREADS']='2';env['OPENBLAS_NUM_THREADS']='2'
    log=R/f'model_{z}_{period}.log'
    with log.open('w') as f:
        result=subprocess.run([sys.executable,'-m','src.advance',z,'--period',period],stdout=f,stderr=subprocess.STDOUT,env=env,check=False)
    return z,'ok' if result.returncode==0 else 'FAILED'

for period in ['validation','test']:
    if period=='test':
        while not Path('results/advance/weather_points.json').exists():
            print('Waiting for checked weather archive',flush=True);time.sleep(20)
    print('PHASE',period,flush=True);failures=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(run_one,z,period) for z in zones]
        for fut in as_completed(futures):
            z,status=fut.result();print(period,z,status,flush=True)
            if status=='FAILED':failures.append(z)
    if failures:raise RuntimeError(f'Check model logs: {failures}')
print('All model phases completed',flush=True)
