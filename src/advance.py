"""Заблаговременное фиксирование расписания задачи с параметризованным дедлайном.

Архивные горизонты выводятся из доступных погодных полей. Срок задачи не
объявляется свойством предприятия. Каждый origin — независимый кейс, не очередь.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import models

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/advance';OUT.mkdir(exist_ok=True)
TZ={z:'Europe/Berlin' for z in models.ZONES}
TZ.update({'ES':'Europe/Madrid','PT':'Europe/Lisbon','FR':'Europe/Paris','NL':'Europe/Amsterdam',
 'BE':'Europe/Brussels','AT':'Europe/Vienna','CH':'Europe/Zurich','PL':'Europe/Warsaw',
 'CZ':'Europe/Prague','SK':'Europe/Bratislava','HU':'Europe/Budapest','RO':'Europe/Bucharest',
 'BG':'Europe/Sofia','SI':'Europe/Ljubljana','HR':'Europe/Zagreb','GR':'Europe/Athens',
 'IT-North':'Europe/Rome','DK1':'Europe/Copenhagen','DK2':'Europe/Copenhagen',
 'SE3':'Europe/Stockholm','SE4':'Europe/Stockholm','NO2':'Europe/Oslo','FI':'Europe/Helsinki',
 'EE':'Europe/Tallinn','LT':'Europe/Vilnius'})


def prepare(raw,zone):
    """Агрегирует исходный ряд цен зоны к целым часам и полным местным суткам."""
    s=pd.Series(raw['price'],index=pd.to_datetime(raw['unix_seconds'],unit='s',utc=True),dtype=float)
    dur=pd.Series(s.index,index=s.index).shift(-1).sub(pd.Series(s.index,index=s.index)).dt.total_seconds()
    dur.iloc[-1]=dur.iloc[-2]
    covered=dur.where(s.notna()).resample('h').sum()
    price=s.resample('h').mean().where(covered.eq(3600))
    d=price.to_frame('price');local=d.index.tz_convert(TZ[zone])
    d['date']=local.strftime('%Y-%m-%d');d['hour']=local.hour;d['dow']=local.day_of_week;d['month']=local.month
    d['is_weekend']=(local.day_of_week>=5).astype(int)
    d=models.complete_days(d.dropna(),TZ[zone]);d.attrs['tz']=TZ[zone]
    d['is_cheap']=d.groupby('date').price.rank(method='first')<=6
    return d
WEATHER=['temperature_2m','wind_speed_100m','shortwave_radiation','cloud_cover']
BASE=['hour','dow','month','horizon','origin_hour_price','origin_day_mean','recent_profile','weekly_price']
GUARD_DAYS=2
SCENARIO_VERSION="advance_preparation_v2"
NAMES={'ridge':'Регрессия','forest':'Лес','boost':'Бустинг'}


def load_prices(zone):
    if zone.startswith('RU-'):
        name='Россия: Европа и Урал' if zone=='RU-EU' else 'Россия: Сибирь'
        path=ROOT/'data/advance/russia_prices.parquet'
        if path.exists():
            x=pd.read_parquet(path);x=x[x.zone==zone].sort_values('time').set_index('time')
            tz='Europe/Moscow' if zone=='RU-EU' else 'Asia/Krasnoyarsk'
            local=x.index.tz_convert(tz);x['date']=local.strftime('%Y-%m-%d');x['hour']=local.hour;x['dow']=local.day_of_week;x['month']=local.month
            d=models.complete_days(x,tz)
        else:d=models.load_market(name,full_history=True)
    else:
        raw=json.loads((ROOT/'data/advance'/f'{zone}.json').read_text())
        d=prepare(raw,zone)
        if zone in ['DE-LU','AT']:d=d[d.date>='2018-10-01'].copy()
    return d[['price','date','hour','dow','month']].copy()


def load_weather(zone):
    paths=sorted((ROOT/'data/advance/weather_all_offsets').glob(f'*_{zone}.parquet'))
    if not paths:raise RuntimeError(f'Нет архивных прогнозов {zone}')
    w=pd.concat([pd.read_parquet(p) for p in paths]).set_index('time').sort_index()
    if not w.index.is_unique:raise ValueError('Дубликаты времени прогноза')
    offsets=sorted({int(c.rsplit('day',1)[1]) for c in w if '_previous_day' in c and c.startswith('temperature_2m')})
    horizons=[o-GUARD_DAYS for o in offsets if o>GUARD_DAYS]
    return w,horizons


def make_panel(d,w,horizons,market_tz=None):
    frames=[]
    market_dates=d.index.tz_convert(market_tz).strftime('%Y-%m-%d') if market_tz else d.date
    day_mean=d.groupby(market_dates).price.mean()
    for h in ([0]+horizons if market_tz else horizons):
        p=d[['price','date','hour','dow','month']].copy()
        p['horizon']=h
        p['origin']=(pd.to_datetime(p.date)-pd.Timedelta(days=h)).dt.strftime('%Y-%m-%d')
        p['origin_hour_price']=models._past_hour(d,h+1)
        p['origin_day_mean']=p.origin.map(day_mean)
        p['recent_profile']=pd.concat([models._past_hour(d,h+1+k) for k in range(7)],axis=1).mean(axis=1,skipna=False)
        weekly_lag=max(7,7*((h+6)//7))
        p['weekly_price']=models._past_hour(d,weekly_lag)
        p['weekday4']=pd.concat([models._past_hour(d,weekly_lag+7*k) for k in range(4)],axis=1).mean(axis=1,skipna=False)
        for col in WEATHER:p[col]=w[f'{col}_previous_day{max(3,h+GUARD_DAYS)}'].reindex(p.index)
        if h==0:
            # Only Portuguese late hours etc. outside the already-cleared market day.
            p=p[market_dates>p.origin]
        p=p.dropna(subset=BASE+['weekday4'])
        frames.append(p)
    panel=pd.concat(frames).sort_values(['origin','horizon','hour'])
    return panel


def make_models():
    prep=lambda:ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['hour','dow','month','horizon'])],remainder=StandardScaler())
    return {'ridge':make_pipeline(prep(),Ridge(alpha=1.)),
      'forest':RandomForestRegressor(n_estimators=64,max_depth=14,min_samples_leaf=12,n_jobs=2,random_state=0),
      'boost':HistGradientBoostingRegressor(max_iter=200,learning_rate=.05,max_leaf_nodes=31,min_samples_leaf=30,early_stopping=False,random_state=0)}


def candidates(d,origin,tz,window_hours,duration=6,min_lead_hours=0):
    release=pd.Timestamp(origin+' 09:00',tz=tz)
    first=release+pd.Timedelta(hours=min_lead_hours)
    deadline=release+pd.Timedelta(hours=window_hours)
    ix=pd.date_range(first,deadline,freq='h',inclusive='left').tz_convert('UTC')
    c=d.reindex(ix)
    if len(c)<duration or c.price.isna().any():return None
    return c


def known_prices(index,origin,zone):
    delivery_tz='Europe/Moscow' if zone.startswith('RU-') else 'Europe/Berlin'
    return index.tz_convert(delivery_tz).strftime('%Y-%m-%d')<=origin


def choose_block(scores,duration=6):
    a=np.asarray(scores,dtype=float)
    if len(a)<duration or not np.isfinite(a).all():raise ValueError('Неполное окно прогнозов')
    return int(np.convolve(a,np.ones(duration),'valid').argmin())


def case_cost(prices,start,duration=6):return float(np.asarray(prices)[start:start+duration].sum())


def profile_scores(train,candidate,width):
    g=(train.month-1)//width
    table=train.groupby([g,'hour']).price.mean()
    keys=pd.MultiIndex.from_arrays([(candidate.month-1)//width,candidate.hour])
    return table.reindex(keys).to_numpy()


def evaluate_cases(d,w,panel,predictions,train,tz,horizons,period,zone,duration=6,min_lead_hours=None):
    rows=[];cut='2025-01-01' if period=='validation' else '2026-01-01'
    end=(pd.Timestamp('2026-01-01')-pd.Timedelta(days=max(horizons))).strftime('%Y-%m-%d') if period=='validation' else '9999-01-01'
    p=panel.dropna(subset=WEATHER).copy()
    p=p[(p.origin>=cut)&(p.origin<end)]
    if p.empty:return pd.DataFrame()
    # Forecasts indexed by target UTC hour AND issue-origin, never by target alone.
    p=p.reset_index(names='target').set_index(['origin','target'])
    for name,pred in predictions.items():p[name]=pred.reindex(p.index)
    normal={col:(train[col].mean(),train[col].std()) for col in ['wind_speed_100m','shortwave_radiation']}
    for origin in sorted(p.index.get_level_values('origin').unique()):
        full=candidates(d,origin,tz,max(horizons)*24,duration,0)
        if full is None:continue
        known=known_prices(full.index,origin,zone)
        future=p.loc[origin].reindex(full.index)
        if future.loc[~known,WEATHER+list(predictions)].isna().any().any():continue
        f={}
        for name in predictions:f[name]=np.where(known,full.price.to_numpy(),future[name].to_numpy())
        for name,col in [('Неделя назад','weekly_price'),('Среднее 4 недель','weekday4'),('Среднее 7 дней','recent_profile')]:
            f[name]=np.where(known,full.price.to_numpy(),future[col].to_numpy())
        index=np.zeros(len(full))
        for col,(mu,sd) in normal.items():
            current=w[f'{col}_previous_day2'].reindex(full.index).to_numpy()
            values=np.where(known,current,future[col].to_numpy())
            index-=.5*(values-mu)/(sd if sd>0 else 1.)
        if not np.isfinite(index).all():continue
        f['Погодный индекс']=index
        for width,name in [(12,'Годовое'),(6,'Полугодовое'),(3,'Квартальное')]:f[name]=profile_scores(train,full,width)
        if any(not np.isfinite(a).all() for a in f.values()):continue
        # Identical origins across every tested deadline and every method.
        for h in horizons:
            leads=[k*24 for k in [0]+horizons if k<h] if min_lead_hours is None else [min_lead_hours]
            for prep in leads:
                n=h*24-prep
                if n<duration:continue
                c=full.iloc[prep:h*24];actual=c.price.to_numpy()
                oracle=case_cost(actual,choose_block(actual,duration),duration)
                baseline=case_cost(actual,0,duration)
                known_blocks=np.convolve(known[prep:h*24].astype(int),np.ones(duration,dtype=int),'valid')==duration
                known_start=None
                if known_blocks.any():
                    sums=np.convolve(actual,np.ones(duration),'valid')
                    known_start=int(np.where(known_blocks,sums,np.inf).argmin())
                options=[('Первый допустимый старт',0)]
                if known_start is not None:options.append(('Только опубликованные цены',known_start))
                options += [(name,choose_block(scores[prep:h*24],duration)) for name,scores in f.items()]
                for name,start in options:
                    cost=case_cost(actual,start,duration)
                    delay=(c.index[start]-pd.Timestamp(origin+' 09:00',tz=tz).tz_convert('UTC')).total_seconds()/3600
                    rows.append({'zone':zone,'period':period,'origin':origin,'window_hours':h*24,'duration_hours':duration,
                       'min_lead_hours':prep,'method':name,'cost':cost,'base_cost':baseline,
                       'oracle_cost':oracle,'regret':cost-oracle,'delay_hours':delay,'start_utc':str(c.index[start]),
                       'finish_utc':str(c.index[start]+pd.Timedelta(hours=duration))})
    return pd.DataFrame(rows)


def indexed_prediction(p,pred):
    return pd.Series(pred,index=pd.MultiIndex.from_arrays([p.origin,p.index],names=['origin','target']))


def run_zone(zone,periods=None):
    print('Preparing',zone,flush=True)
    d=load_prices(zone);w,horizons=load_weather(zone)
    tz=TZ.get(zone,'Europe/Moscow' if zone=='RU-EU' else 'Asia/Krasnoyarsk')
    panel=make_panel(d,w,horizons,'Europe/Moscow' if zone.startswith('RU-') else 'Europe/Berlin')
    matched=panel.dropna(subset=WEATHER)
    records=[];metric_rows=[];fit_rows=[]
    for period,cutoff in [('validation','2025-01-01'),('test','2026-01-01')]:
        if periods and period not in periods:continue
        train=matched[matched.date<cutoff]
        origin_end=(pd.Timestamp('2026-01-01')-pd.Timedelta(days=max(horizons))).strftime('%Y-%m-%d') if period=='validation' else '9999-01-01'
        last_origin=(pd.Timestamp(d.date.max())-pd.Timedelta(days=max(horizons))).strftime('%Y-%m-%d')
        future=matched[(matched.origin>=cutoff)&(matched.origin<origin_end)&(matched.origin<=last_origin)]
        if len(train)<1000:raise ValueError(f'Мало обучения {zone} {period}: {len(train)}')
        pred={}
        for weather in [False,True]:
            cols=BASE+(WEATHER if weather else [])
            for key,model in make_models().items():
                name=NAMES[key]+(' + погода' if weather else ' без погоды')
                print('Fit',zone,period,name,len(train),flush=True)
                t=time.perf_counter();model.fit(train[cols],train.price);elapsed=time.perf_counter()-t
                values=model.predict(future[cols]);pred[name]=indexed_prediction(future,values)
                fit_rows.append({'zone':zone,'period':period,'method':name,'rows':len(train),'fit_seconds':elapsed})
        # Training prices stop strictly before model-fit date; no test-year seasonal fitting.
        history=d[(d.date>=train.date.min())&(d.date<cutoff)]
        cases=evaluate_cases(d,w,panel,pred,history.join(w[[f'{v}_previous_day3' for v in WEATHER]].rename(columns={f'{v}_previous_day3':v for v in WEATHER})),tz,horizons,period,zone)
        # Forecast normalizers must use forecast variables only; history join above preserves prices/calendar.
        if cases.empty:raise ValueError(f'Нет полных случаев {zone} {period}')
        valid_origins=set(cases.origin.unique())
        truth=indexed_prediction(future,future.price.to_numpy())
        lead=indexed_prediction(future,future.horizon.to_numpy())
        for name,values in pred.items():
            error=values-truth
            good=error.index.get_level_values('origin').isin(valid_origins)
            for h in horizons:
                e=error[good & lead.eq(h).to_numpy()]
                metric_rows.append({'zone':zone,'period':period,'method':name,'horizon_days':h,'hours':len(e),
                    'MAE':e.abs().mean(),'RMSE':np.sqrt(np.square(e).mean())})
        # Full price history is tested separately; the paired weather ablation above
        # always has IDENTICAL training rows for with/without weather.
        hist_predictions={}
        hist_metrics=[]
        for years,label in [(1,'История: год'),(2,'История: два года'),(None,'История: весь архив')]:
            hist=panel[panel.date<cutoff]
            if years:hist=hist[hist.date>=(pd.Timestamp(cutoff)-pd.DateOffset(years=years)).strftime('%Y-%m-%d')]
            model=make_models()['ridge'];t=time.perf_counter();model.fit(hist[BASE],hist.price)
            vals=model.predict(future[BASE]);hist_predictions[label]=indexed_prediction(future,vals)
            fit_rows.append({'zone':zone,'period':period,'method':label,'rows':len(hist),'fit_seconds':time.perf_counter()-t})
            for h in horizons:
                keep=future.horizon.eq(h)&future.origin.isin(valid_origins)
                err=vals[keep.to_numpy()]-future.loc[keep,'price'].to_numpy()
                hist_metrics.append({'zone':zone,'period':period,'method':label,'horizon_days':h,
                    'MAE':np.abs(err).mean(),'RMSE':np.sqrt(np.square(err).mean()),'rows':len(hist),
                    'train_first':hist.date.min(),'train_last':hist.date.max()})
        hist_cases=evaluate_cases(d,w,panel,hist_predictions,history.join(w[[f'{v}_previous_day3' for v in WEATHER]].rename(columns={f'{v}_previous_day3':v for v in WEATHER})),tz,horizons,period,zone)
        hist_cases=hist_cases[hist_cases.method.str.startswith('История:')]
        hist_cases.to_parquet(OUT/f'history_cases_{zone}_{period}.parquet',index=False)
        pd.DataFrame(hist_metrics).to_csv(OUT/f'history_metrics_{zone}_{period}.csv',index=False)
        cases.to_parquet(OUT/f'cases_{zone}_{period}.parquet',index=False)
        records.append({'scenario_version':SCENARIO_VERSION,'zone':zone,'period':period,'origins':cases.origin.nunique(),'first':cases.origin.min(),'last':cases.origin.max(),
                        'train_first':train.date.min(),'train_last':train.date.max(),'horizons':json.dumps(horizons)})
    for stem,rows in [('forecast_metrics',metric_rows),('timings',fit_rows),('coverage',records)]:
        path=OUT/f'{stem}_{zone}.csv';frame=pd.DataFrame(rows)
        if path.exists():
            old=pd.read_csv(path);old=old[~old.period.isin(frame.period.unique())];frame=pd.concat([old,frame],ignore_index=True)
        frame.to_csv(path,index=False)
    print('Finished',zone,flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('zones',nargs='*');parser.add_argument('--period',choices=['validation','test'])
    args=parser.parse_args()
    for z in args.zones or list(models.ZONES)+['RU-EU','RU-SIB']:run_zone(z,[args.period] if args.period else None)
