import subprocess
import sys
import time
from pathlib import Path

log=Path('results/advance/model_run.log')
while True:
    text=log.read_text() if log.exists() else ''
    if 'All model phases completed' in text:break
    if 'RuntimeError:' in text:raise RuntimeError('First model pass failed; inspect log')
    time.sleep(10)
with Path('results/advance/model_run_checked.log').open('w') as f:
    result=subprocess.run([sys.executable,'scripts/run_advance_models.py'],stdout=f,stderr=subprocess.STDOUT,check=False)
raise SystemExit(result.returncode)
