"""Полный пересчёт исследовательской части: python -m src.analysis.

Не меняет источники: читает energy.db; сетевые обзоры сохраняются HTTP-кэшем.
Метод выбирается на январе–сентябре 2025, затем оценивается на нетронутом тесте.
"""
import json
import sqlite3
import time
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.inspection import permutation_importance
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src import models

OUT=Path('results'); OUT.mkdir(exist_ok=True)
FIG=Path('figures'); FIG.mkdir(exist_ok=True)
VAL_START='2025-01-01'
COLORS=['#2366a4','#cb5c24','#398365','#8a6398','#ba9226']
FEAT_NAMES={
    'baseline':'базовый недельный профиль',
    'shortwave_radiation':'солнечная радиация',
    'wind_speed_100m':'скорость ветра (100 м)',
    'lag_day':'цена за сутки (D−1)',
    'hour':'местный час',
    'dow':'день недели',
    'day_mean_lag':'средняя цена суток D−1',
    'temperature_2m':'температура воздуха (2 м)',
    'lag_week':'цена неделю назад (D−7)',
    'month':'месяц',
    'cloud_cover':'облачность',
    'is_holiday':'праздничный день',
    'is_weekend':'выходной день',
}
plt.rcParams.update({'figure.figsize':(10,4),'axes.spines.top':False,'axes.spines.right':False,
                     'axes.grid':True,'grid.alpha':.2,'font.family':'DejaVu Sans','font.size':10})
def save_table(name,df):
    df.to_csv(OUT/(name+'.csv'),index=True)
    return df

def save_fig(name):
    plt.tight_layout();plt.savefig(FIG/(name+'.png'),dpi=170,bbox_inches='tight');plt.close()

def daily_cost(d,picked):
    return d.price.where(picked).groupby(d.date).sum(min_count=6)

def block_bootstrap(base,chosen,seed=0):
    """Парный moving-block bootstrap: блок 7 суток, 1000 повторов."""
    a=np.column_stack([base.to_numpy(),chosen.to_numpy()]);n=len(a)
    rng=np.random.default_rng(seed); estimates=[]
    for _ in range(1000):
        starts=rng.integers(0,n-6,size=int(np.ceil(n/7)))
        ix=np.concatenate([np.arange(s,s+7) for s in starts])[:n]
        b,c=a[ix].mean(axis=0)
        estimates.append(100*(1-c/b) if b>0 else np.nan)
    return np.nanpercentile(estimates,[2.5,97.5])

def cluster_shapes(df,col='price'):
    """Обычные 24-часовые сутки: DST исключается только из анализа формы."""
    counts=df.groupby('date').size()
    matrix=df[df.date.isin(counts[counts==24].index)].pivot(index='date',columns='hour',values=col)
    matrix=matrix.reindex(columns=range(24)).dropna()
    return matrix.sub(matrix.mean(axis=1),axis=0).div(matrix.std(axis=1),axis=0).dropna()

def load_cluster_analysis(market,df):
    train,_=models.split(df,market)
    shape=cluster_shapes(train,'load')
    recent=cluster_shapes(df[df.date>='2025-01-01'],'load')
    scores={k:silhouette_score(shape,KMeans(n_clusters=k,n_init=10,random_state=0).fit_predict(shape),
                               sample_size=min(1000,len(shape)),random_state=0) for k in range(2,7)}
    k=max(scores,key=scores.get)
    km=KMeans(n_clusters=k,n_init=10,random_state=0).fit(shape)
    labels=pd.Series(km.predict(recent),index=recent.index,name='кластер_нагрузки')
    info=df.groupby('date').agg(нагрузка=('load','mean'),цена=('price','mean'),доля_выходных=('is_weekend','mean'),
                                доля_праздников=('is_holiday','mean'),температура=('temperature_2m','mean')).join(labels).dropna()
    rows=[]
    for cl,g in info.groupby('кластер_нагрузки'):
        rows.append({'рынок':market,'k':k,'силуэт':scores[k],'кластер':int(cl)+1,'дней':len(g),
                     'средняя нагрузка':g['нагрузка'].mean(),'средняя цена':g['цена'].mean(),
                     'доля выходных, %':100*g['доля_выходных'].mean(),
                     'доля праздников, %':100*g['доля_праздников'].mean(),
                     'температура, °C':g['температура'].mean()})
    return pd.DataFrame(rows)

def cluster_analysis(market,df,test,pred):
    train,_=models.split(df,market)
    shape=cluster_shapes(train)
    recent=cluster_shapes(df[df.date>='2025-01-01'])
    options=[]
    for k in range(2,7):
        fits=[KMeans(n_clusters=k,n_init=10,random_state=seed).fit(shape) for seed in [0,1,2]]
        score=silhouette_score(shape,fits[0].labels_,sample_size=min(1000,len(shape)),random_state=0)
        stability=np.mean([adjusted_rand_score(a.labels_,b.labels_) for a,b in combinations(fits,2)])
        options.append({'k':k,'силуэт':score,'устойчивость ARI':stability})
    quality=pd.DataFrame(options).set_index('k');k=int(quality['силуэт'].idxmax())
    km=KMeans(n_clusters=k,n_init=10,random_state=0).fit(shape)
    labels=pd.Series(km.predict(recent),index=recent.index,name='кластер')
    info=df.groupby('date').agg(доля_выходных=('is_weekend','mean'),радиация=('shortwave_radiation','mean'),
                                температура=('temperature_2m','mean'),ветер=('wind_speed_100m','mean')).join(labels).dropna()
    summary=info.groupby('кластер').agg(дней=('доля_выходных','size'),доля_выходных=('доля_выходных','mean'),
                                       радиация=('радиация','mean'),температура=('температура','mean'),ветер=('ветер','mean'))
    d=test.assign(pred=pred)
    fixed=models.best_block(train)
    base=daily_cost(d,models.static_hours(d,fixed))
    cost=daily_cost(d,models.block_hours(d,'pred'))
    diag=pd.DataFrame({'база':base,'прогноз':cost,'MAE':(d.price-d.pred).abs().groupby(d.date).mean()}).join(labels).dropna()
    metrics=diag.groupby('кластер').agg(суток=('MAE','size'),MAE=('MAE','mean'),база=('база','mean'),прогноз=('прогноз','mean'))
    metrics['экономия, %']=100*(1-metrics['прогноз']/metrics['база'])
    return quality,k,pd.DataFrame(km.cluster_centers_,columns=range(24)),summary,metrics,labels

def run():
    print('Чтение данных',flush=True)
    data={m:models.load_market(m) for m in models.MARKETS}
    full={m:models.load_market(m,full_history=True) for m in models.MARKETS}
    features=models.CALENDAR+models.LAGS+models.WEATHER
    metrics=[];choices=[];ablation=[];horizons=[];times=[];predictions={};tests={};selected={}
    for market,raw in data.items():
        print('Модели:',market,flush=True)
        df=models.add_lags(raw);train,test=models.split(df,market);tests[market]=test
        sub=train[train.date<VAL_START];val=train[train.date>=VAL_START]
        val_cost={'Базовое правило':models.block_cost(val,'baseline')}
        for name,model in models.make_models().items():
            model.fit(sub[features],sub.price)
            val_cost[name]=models.block_cost(val.assign(pred=model.predict(val[features])),'pred')
        selected[market]=min(val_cost,key=val_cost.get)
        choices.append({'рынок':market,'метод':selected[market],'стоимость на валидации':min(val_cost.values())})
        predictions[market]={'Базовое правило':test.baseline.to_numpy()}
        base_result=models.evaluate(train,test,test.baseline)
        metrics.append({'рынок':market,'метод':'Базовое правило',**base_result})
        for name,model in models.make_models().items():
            t=time.perf_counter();model.fit(train[features],train.price);fit=time.perf_counter()-t
            t=time.perf_counter();pred=model.predict(test[features]);forecast=time.perf_counter()-t
            times.append({'рынок':market,'метод':name,'обучение, с':fit,'прогноз, с':forecast})
            predictions[market][name]=pred
            metrics.append({'рынок':market,'метод':name,**models.evaluate(train,test,pred)})
            if name=='Градиентный бустинг' and market=='Германия':
                importance=permutation_importance(model,test[features],test.price,scoring='neg_mean_absolute_error',n_repeats=3,random_state=0)
                s=pd.Series(importance.importances_mean,index=features).sort_values()
                save_table('importance_de',s.rename('рост MAE').to_frame())
                s.rename(index=FEAT_NAMES).plot.barh(color=COLORS[0],figsize=(8,5));plt.xlabel('рост MAE при перестановке, евро/МВт·ч');save_fig('importance_de')
        supply_cols=[c for c in ['load_lag','residual_load_lag','res_share_lag','hydro_lag','thermal_lag'] if c in df]
        abl_sets=[('без погоды',models.CALENDAR+models.LAGS),('с погодой',features)]
        if supply_cols:
            abl_sets.append(('с погодой и генерацией D-1',features+supply_cols))
        if market=='Германия':
            abl_sets.append(('с погодой и новостями',features+models.NEWS))
        for set_name,cols in abl_sets:
            gb=models.make_models()['Градиентный бустинг'].fit(train[cols],train.price)
            ablation.append({'рынок':market,'признаки':set_name,**models.evaluate(train,test,gb.predict(test[cols]))})
        for horizon in [1,7]:
            tr,te=models.split(models.add_lags(raw,horizon),market)
            gb=models.make_models()['Градиентный бустинг'].fit(tr[features],tr.price)
            for name,pred in [('базовое правило',te.baseline),('бустинг',gb.predict(te[features]))]:
                horizons.append({'рынок':market,'горизонт':horizon,'метод':name,**models.evaluate(tr,te,pred)})
    table=save_table('metrics',pd.DataFrame(metrics))
    save_table('selection',pd.DataFrame(choices));save_table('ablation',pd.DataFrame(ablation));save_table('horizons',pd.DataFrame(horizons))
    save_table('model_times',pd.DataFrame(times))
    summary=[]
    for market,test in tests.items():
        name=selected[market];pred=predictions[market][name];d=test.assign(pred=pred)
        train,_=models.split(models.add_lags(data[market]),market)
        first=models.best_block(train)
        base=daily_cost(d,models.static_hours(d,first));cost=daily_cost(d,models.block_hours(d,'pred'))
        baseline=daily_cost(d,models.block_hours(d,'baseline'))
        lo,hi=block_bootstrap(base,cost)
        result=table[(table['рынок']==market)&(table['метод']==name)].iloc[0].to_dict()
        result.update({'CI 2.5%':lo,'CI 97.5%':hi,'добавка к базовому правилу, п.п.':100*(baseline.mean()-cost.mean())/base.mean()})
        summary.append(result)
        d['selected_block']=models.block_hours(d,'pred');d['baseline_block']=models.block_hours(d,'baseline')
        d.to_csv(OUT/('forecast_'+str(list(data).index(market))+'.csv'))
    summary=save_table('selected_metrics',pd.DataFrame(summary))
    print('Профили и потребление',flush=True)
    recent={m:d[d.date>='2025-01-01'] for m,d in full.items()}
    weekday=pd.DataFrame({m:d.groupby('dow').price.mean()/d.price.mean() for m,d in recent.items()}).T
    monthly=pd.DataFrame({m:d[d.date>='2024-01-01'].groupby('month').price.mean()/d[d.date>='2024-01-01'].price.mean() for m,d in full.items()}).T
    save_table('weekday_price',weekday);save_table('monthly_price',monthly)
    _fig,ax=plt.subplots()
    for (m,d),c in zip(recent.items(),COLORS):ax.plot(d.groupby('hour').price.mean()/d.price.mean(),label=m,color=c)
    ax.set(xlabel='местный час',ylabel='средняя цена часа / средняя за период',xticks=range(0,24,2));ax.legend(fontsize=8);save_fig('daily_profile')
    loadstats=[];factor_rows=[];_fig,axes=plt.subplots(1,2,figsize=(11.5,4.2))
    ax2=axes[1].twinx()
    ax2.spines['top'].set_visible(False)
    for (m,d),c in zip(recent.items(),COLORS):
        if 'load' not in d:continue
        h=d.groupby('hour')['load'].mean()/d['load'].mean();mon=d.groupby('month')['load'].mean()/d['load'].mean()
        temp_mon=d.groupby('month')['temperature_2m'].mean()
        axes[0].plot(h,label=m,color=c,lw=1.8)
        axes[1].plot(mon,label=m,color=c,lw=1.8)
        ax2.plot(temp_mon,color=c,ls='--',lw=1.3,alpha=0.8)
        week=d[d.dow<5]['load'].mean();weekend=d[d.dow>=5]['load'].mean()
        reg_mon=d[(d.dow<5)&(d.is_holiday==0)].groupby('month')['load'].mean()
        hol_obs=d[(d.dow<5)&(d.is_holiday==1)]
        hol_diff=100*(hol_obs['load'].mean()/hol_obs['month'].map(reg_mon).mean()-1) if len(hol_obs) else np.nan
        loadstats.append({'рынок':m,'выходные к будням, %':100*(weekend/week-1),
                          'праздники к будням, %':hol_diff,'час минимума':int(h.idxmin()),
                          'час максимума':int(h.idxmax()),'размах / средняя, %':100*(h.max()-h.min()),
                          'корреляция спроса и цены':d['load'].corr(d.price,method='spearman'),
                          'корреляция нагрузки и температуры':d['load'].corr(d['temperature_2m'],method='spearman')})
        for col in ['load','residual_load','res_share','solar','wind','gas','eu_res_share','thermal','hydro']:
            if col in d and d[col].std()>0:
                factor_rows.append({'рынок':m,'показатель':col,
                                    'rho с ценой':d[col].corr(d.price,method='spearman'),
                                    'rho с нагрузкой':d[col].corr(d['load'],method='spearman')})
    axes[0].set(xlabel='местный час',ylabel='нагрузка / средняя')
    axes[1].set(xlabel='месяц',ylabel='нагрузка / средняя (сплошная)',xticks=range(1,13))
    ax2.set_ylabel('температура, °C (пунктир)')
    ax2.grid(False)
    axes[0].legend(fontsize=8)
    save_fig('load_patterns');save_table('load_statistics',pd.DataFrame(loadstats));save_table('factor_corr',pd.DataFrame(factor_rows))
    with sqlite3.connect(f'file:{models.DB}?mode=ro',uri=True) as con:
        news_df=pd.read_sql("SELECT topic as тема, COUNT(*) as статей, AVG(price_signal) as средний_знак FROM news GROUP BY topic ORDER BY статей DESC",con)
    save_table('news_topics',news_df)
    de=full['Германия'];annual=de.assign(year=de.date.str[:4]).groupby('year').agg(price=('price','mean'),negative=('price',lambda x:int((x<0).sum())),res_share=('res_share','mean'))
    save_table('annual',annual)
    annual_plot=annual.rename(index={'2026':'2026*'})
    _fig,axs=plt.subplots(1,2,figsize=(10,3.6));annual_plot.price.plot.bar(ax=axs[0],color=COLORS[0],rot=0);annual_plot.negative.plot.bar(ax=axs[1],color=COLORS[1],rot=0)
    axs[0].set(xlabel='год',ylabel='евро/МВт·ч');axs[1].set(xlabel='год',ylabel='часов с отрицательной ценой');save_fig('annual_de')
    pd.DataFrame({m:d[models.WEATHER].corrwith(d.price,method='spearman') for m,d in recent.items()}).to_csv(OUT/'weather_corr.csv')
    print('Кластеры',flush=True)
    load_cl=[]
    for market,key in [('Германия','de'),('Россия: Европа и Урал','ru')]:
        q,k,centers,desc,diagnostics,labels=cluster_analysis(market,data[market],tests[market],predictions[market][selected[market]])
        for name,frame in [('cluster_quality_',q),('cluster_summary_',desc),('cluster_metrics_',diagnostics)]:save_table(name+key,frame)
        labels.to_csv(OUT/('cluster_labels_'+key+'.csv'))
        _fig,ax=plt.subplots()
        for i,row in centers.iterrows():ax.plot(row,label=f'тип {i+1}',color=COLORS[i%len(COLORS)])
        ax.set(xlabel='местный час',ylabel='стандартизованная цена',title=f'{market}: k={k}, выбор по силуэту на обучении');ax.legend();save_fig('clusters_'+key)
        load_cl.append(load_cluster_analysis(market,data[market]))
    save_table('load_clusters',pd.concat(load_cl,ignore_index=True))
    print('Волатильность',flush=True)
    daily=de.groupby('date').price.mean();mean=daily.rolling(20).mean().shift(1);sd=daily.rolling(20).std().shift(1)
    bands=pd.DataFrame({'price':daily,'mean':mean,'lower':mean-2*sd,'upper':mean+2*sd}).dropna()
    bands['outside']=(bands.price<bands.lower)|(bands.price>bands.upper)
    save_table('bollinger_daily',bands)
    de_test=tests['Германия'].assign(pred=predictions['Германия'][selected['Германия']])
    de_day_mae=(de_test.price-de_test.pred).abs().groupby(de_test.date).mean()
    bw_rows=[]
    for w in [7,14,20,30]:
        m_w=daily.rolling(w).mean().shift(1);s_w=daily.rolling(w).std().shift(1)
        b_w=pd.DataFrame({'price':daily,'lower':m_w-2*s_w,'upper':m_w+2*s_w}).dropna()
        b_w['outside']=(b_w.price<b_w.lower)|(b_w.price>b_w.upper)
        joined=b_w.join(de_day_mae.rename('mae')).dropna()
        bw_rows.append({'окно, суток':w,
                        'выходов за ±2σ (с 2025 г.), %':100*b_w[b_w.index>='2025-01-01'].outside.mean(),
                        'MAE внутри коридора':joined[~joined.outside]['mae'].mean(),
                        'MAE вне коридора':joined[joined.outside]['mae'].mean()})
    save_table('bollinger_windows',pd.DataFrame(bw_rows).set_index('окно, суток'))
    bandinfo={'window_days':20,'sigma':2,'outside_2025_onward_pct':100*bands[bands.index>='2025-01-01'].outside.mean()}
    (OUT/'bollinger.json').write_text(json.dumps(bandinfo,ensure_ascii=False,indent=2))
    last=bands.iloc[-180:];x=pd.to_datetime(last.index)
    _fig,ax=plt.subplots();ax.plot(x,last.price,label='средняя цена суток');ax.plot(x,last['mean'],label='средняя 20 прошлых суток')
    ax.fill_between(x,last.lower,last.upper,alpha=.2,label='средняя ± 2σ');ax.set_ylabel('евро/МВт·ч');ax.legend(fontsize=8);save_fig('bollinger')
    print('Память базового правила',flush=True)
    memory=pd.concat({m:models.baseline_windows(m) for m in models.MARKETS},names=['рынок','правило']);save_table('baseline_windows',memory)
    _fig,ax=plt.subplots()
    for (m,t),c in zip(memory.groupby(level=0,sort=False),COLORS):ax.plot(range(4),t['экономия к постоянному графику, %'],marker='o',label=m,color=c)
    ax.set_xticks(range(4),list(models.BASELINE_WINDOWS));ax.set_ylabel('экономия к постоянному графику, %');ax.legend(fontsize=8);save_fig('baseline_windows')
    finish()


def finish():
    full={m:models.load_market(m,full_history=True) for m in models.MARKETS}
    summary=pd.read_csv(OUT/'selected_metrics.csv',index_col=0)
    times=pd.read_csv(OUT/'model_times.csv',index_col=0).to_dict('records')
    table=pd.read_csv(OUT/'metrics.csv',index_col=0)
    selected=dict(zip(summary['рынок'],summary['метод']))
    print('26 зон',flush=True)
    end=min(d.date.max() for d in full.values());overview=save_table('zones_overview',models.zones_overview('2023-01-01',end))
    mix=save_table('generation_mix',models.zones_with_mix(overview))
    shares=['доля ветра','доля солнца','доля ГЭС','доля ископаемого','доля АЭС','ветер − солнце']
    associations=[]
    # Одна строка на страну: несколько зон не являются независимыми странами.
    countries=mix.groupby('страна')[shares+['потолок экономии, %']].mean()
    for c in shares:
        rho,p=spearmanr(countries[c],countries['потолок экономии, %'])
        associations.append({'признак':c,'rho':rho,'p':p,'стран':len(countries)})
    a=pd.DataFrame(associations);order=np.argsort(a.p.to_numpy());corrected=np.empty(len(a));running=0
    for rank,i in enumerate(order):running=max(running,(len(a)-rank)*a.loc[i,'p']);corrected[i]=min(1,running)
    a['p Holm']=corrected;save_table('associations',a)
    t=overview.sort_values('потолок экономии, %');ax=t[['потолок экономии, %','экономия базового правила, %']].plot.barh(figsize=(10,8),color=['#b5bcc4',COLORS[0]])
    ax.set_xlabel('снижение переменной энергетической стоимости, %');save_fig('zones_overview')
    _fig,ax=plt.subplots()
    ax.scatter(countries['ветер − солнце']*100,countries['потолок экономии, %'])
    for country,row in countries.iterrows():ax.annotate(country,(row['ветер − солнце']*100,row['потолок экономии, %']),fontsize=8)
    ax.set(xlabel='перевес ветра над солнцем (ВЭС − СЭС), п.п. выработки',ylabel='средний потолок экономии по стране, %');save_fig('zones_mix')
    _fig,axes=plt.subplots(1,5,figsize=(15,4))
    for ax,(_,r) in zip(axes,summary.iterrows()):
        vals=[r['стоимость: постоянный график'],r['стоимость: по прогнозу'],r['стоимость: идеальный выбор']]
        ax.bar(['фикс.','прогноз','известные\nцены'],vals,color=['#b5bcc4',COLORS[0],COLORS[2]])
        ax.set_title(r['рынок'].replace('Россия: ','').replace('Швеция-4 (юг)','Швеция SE4'),fontsize=9)
        ax.tick_params(axis='x',labelsize=8)
    axes[0].set_ylabel('валюта рынка / 6 МВт·ч');save_fig('economy')
    _fig,ax=plt.subplots()
    timing=pd.DataFrame(times)
    for (m,g),c in zip(table.groupby('рынок',sort=False),COLORS):
        tt=timing[timing['рынок']==m].set_index('метод')['обучение, с']
        x=[tt.get(name,.001) for name in g['метод']]
        ax.scatter(x,g['совпадение часов блока, %'],label=m,color=c)
    ax.set(xscale='log',xlabel='время обучения, с',ylabel='совпадение с оптимальным блоком, %');ax.legend(fontsize=8);save_fig('methods_time')
    metadata={'as_of':'2026-11-06','data_end':end,'split':models.SPLIT,'validation_start':VAL_START,
              'weather':'retrospective reanalysis, optimistic scenario','selected_models':selected,
              'cluster_k':{key:int(pd.read_csv(OUT/('cluster_quality_'+key+'.csv')).sort_values('силуэт').iloc[-1]['k']) for key in ['de','ru']}}
    (OUT/'analysis.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    print(summary[['рынок','метод','экономия к постоянному графику, %','CI 2.5%','CI 97.5%']].to_string(index=False),flush=True)
    print('Пересчёт завершён',flush=True)

if __name__=='__main__':
    import sys
    finish() if '--finish' in sys.argv else run()
