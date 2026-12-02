import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src import models
from src.etl import load_russia

raw=load_russia('2026-11-05','2026-11-07')
raw['zone']=raw.zsp.str.startswith('FZSB').map({True:'RU-SIB',False:'RU-EU'})
raw['cost']=raw.price*raw.load
new=raw.groupby(['zone','time']).agg(cost=('cost','sum'),load=('load','sum')).reset_index()
new['price']=new.cost/new.load
frames=[]
for code,name in [('RU-EU','Россия: Европа и Урал'),('RU-SIB','Россия: Сибирь')]:
 d=models.load_market(name,full_history=True)[['price']].reset_index();d['zone']=code
 frames.append(d)
all_data=pd.concat(frames+[new[['time','price','zone']]],ignore_index=True).drop_duplicates(['zone','time'],keep='last')
all_data.to_parquet('data/advance/russia_prices.parquet',index=False)
print(all_data.groupby('zone').time.agg(['min','max','size']))
