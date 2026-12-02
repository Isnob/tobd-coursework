import os
import sys
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR','/tmp/tobd-mpl')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src import models
from src.advance import OUT, load_prices

rows=[];annual=[];profiles=[]
fig,axes=plt.subplots(7,4,figsize=(16,20))
for ax,z in zip(axes.flat,list(models.ZONES)+['RU-EU','RU-SIB']):
    d=load_prices(z);year=d.date.str[:4]
    recent=d[d.date>='2024-01-01'].copy();recent['quarter']=(recent.month-1)//3+1
    rows.append({'zone':z,'first_date':d.date.min(),'last_date':d.date.max(),'hours':len(d),'days':d.date.nunique(),
      'mean_price':d.price.mean(),'negative_hours_pct':100*(d.price<0).mean(),'mean_2026':d[d.date>='2026-01-01'].price.mean()})
    a=d.groupby(year).price.agg(['mean','std','count','min','max']).reset_index().rename(columns={'date':'year'});a['zone']=z;annual.append(a)
    p=recent.groupby(['month','dow','hour']).price.agg(['mean','std','count']).reset_index();p['zone']=z;profiles.append(p)
    for q,g in recent.groupby('quarter'):
        h=g.groupby('hour').price.mean();ax.plot(h.index,h,label=f'Q{q}')
    ax.set_title(z);ax.set_xticks([0,6,12,18,23]);ax.grid(alpha=.2)
    if z=='DE-LU':ax.legend(fontsize=8)
    print(z,d.date.min(),d.date.max(),flush=True)
pd.DataFrame(rows).to_csv(OUT/'eda_coverage.csv',index=False)
pd.concat(annual).to_csv(OUT/'eda_annual.csv',index=False);pd.concat(profiles).to_csv(OUT/'eda_profiles.csv',index=False)
fig.suptitle('Внутрисуточные цены по кварталам, доступные данные с 2024 года\nИндивидуальные шкалы EUR/МВт·ч; RU-EU и RU-SIB — RUB/МВт·ч',fontsize=14)
fig.tight_layout(rect=(0,0,1,.96));fig.savefig(OUT/'eda_profiles.png',dpi=140)
