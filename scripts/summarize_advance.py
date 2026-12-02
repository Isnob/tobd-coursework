"""Сводка нового протокола: выбор только на валидации, парные сравнения."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src import models
from src.advance import OUT, SCENARIO_VERSION

FAMILIES={
 'Календарное':['Годовое','Полугодовое','Квартальное'],
 'Ценовое правило':['Неделя назад','Среднее 4 недель','Среднее 7 дней'],
 'Погодный индекс':['Погодный индекс'],
 'ML без погоды':['Регрессия без погоды','Лес без погоды','Бустинг без погоды'],
 'ML с погодой':['Регрессия + погода','Лес + погода','Бустинг + погода'],
 'Первый старт':['Первый допустимый старт'],
 'Опубликованные цены':['Только опубликованные цены']}


def bootstrap_means(a,block=14,seed=0,repeats=1000):
    n=len(a);block=min(block,n);rng=np.random.default_rng(seed)
    starts=rng.integers(0,n-block+1,size=(repeats,int(np.ceil(n/block))))
    ix=(starts[:,:,None]+np.arange(block)).reshape(repeats,-1)[:,:n]
    return a[ix].mean(axis=1)


def run():
    metrics=[];selected=[];paired=[];periods=[];exclusions=[];history=[];forecast=[];timings=[]
    zones=list(models.ZONES)+['RU-EU','RU-SIB']
    for zone in zones:
        info=pd.read_csv(OUT/f'coverage_{zone}.csv')
        if not info.scenario_version.eq(SCENARIO_VERSION).all():raise ValueError(f'Старый сценарий {zone}')
        val=pd.read_parquet(OUT/f'cases_{zone}_validation.parquet')
        test=pd.read_parquet(OUT/f'cases_{zone}_test.parquet')
        all_data=pd.concat([val,test],ignore_index=True)
        for phase,d in [('validation',val),('test',test)]:
            origins=sorted(d.origin.unique());expected=pd.date_range(origins[0],origins[-1]).strftime('%Y-%m-%d')
            for origin in set(expected)-set(origins):exclusions.append({'zone':zone,'period':phase,'origin':origin,'reason':'incomplete joint price/forecast case'})
        for (window,lead),t in test.groupby(['window_hours','min_lead_hours']):
            v=val[(val.window_hours==window)&(val.min_lead_hours==lead)]
            pivot=t.pivot(index='origin',columns='method',values='cost').sort_index()
            assert pivot.notna().all().all(),(zone,window,lead)
            expected=set(pivot.index)
            assert set(test[(test.window_hours==window)&(test.min_lead_hours==lead)].origin)==expected
            means=pivot.mean();boot=bootstrap_means(pivot.to_numpy());b=pd.DataFrame(boot,columns=pivot.columns)
            base='Первый допустимый старт';base_mean=means[base]
            annual_mean=means['Годовое'];quarter_mean=means['Квартальное']
            vmean=v.groupby('method').cost.mean()
            chosen={fam:vmean[vmean.index.intersection(names)].idxmin() for fam,names in FAMILIES.items() if len(vmean.index.intersection(names))}
            calendar=chosen['Календарное'];simple=chosen['Ценовое правило']
            overall=vmean.idxmin()
            for method in means.index:
                subset=t[t.method==method];cost=means[method]
                loss=cost-base_mean
                records={'zone':zone,'currency':'RUB' if zone.startswith('RU-') else 'EUR','window_hours':window,
                   'min_lead_hours':lead,'method':method,'cases':len(pivot),'cost':cost,'base_cost':base_mean,
                   'saving_currency':-loss,'saving_pct':100*(1-cost/base_mean) if base_mean>0 else np.nan,
                   'saving_vs_annual_pct':100*(1-cost/annual_mean) if annual_mean>0 else np.nan,
                   'saving_vs_quarter_pct':100*(1-cost/quarter_mean) if quarter_mean>0 else np.nan,
                   'regret':subset.regret.mean(),'delay_hours':subset.delay_hours.mean(),
                   'loss_fraction_pct':100*(subset.cost>subset.base_cost).mean()}
                metrics.append(records)
            for family,method in chosen.items():
                cost=means[method];saving=base_mean-cost
                curve=100*(1-b[method]/b[base]);lo,hi=np.percentile(curve,[2.5,97.5]) if base_mean>0 else (np.nan,np.nan)
                curve_ann=100*(1-b[method]/b['Годовое']);alo,ahi=np.percentile(curve_ann,[2.5,97.5]) if annual_mean>0 else (np.nan,np.nan)
                delta=b[calendar]-b[method];dlo,dhi=np.percentile(delta,[2.5,97.5])
                avg_delay=t[t.method==method].delay_hours.mean()-lead
                selected.append({'zone':zone,'currency':'RUB' if zone.startswith('RU-') else 'EUR','window_hours':window,
                  'min_lead_hours':lead,'family':family,'method':method,'overall_selected':method==overall,'cases':len(pivot),
                  'cost':cost,'saving_pct':100*(1-cost/base_mean) if base_mean>0 else np.nan,'CI_low':lo,'CI_high':hi,
                  'saving_vs_annual_pct':100*(1-cost/annual_mean) if annual_mean>0 else np.nan,'ann_CI_low':alo,'ann_CI_high':ahi,
                  'saving_currency':saving,'delta_vs_calendar':means[calendar]-cost,'delta_cal_CI_low':dlo,'delta_cal_CI_high':dhi,
                  'delta_vs_simple':means[simple]-cost,
                  'delta_vs_known':means.get('Только опубликованные цены',np.nan)-cost,
                  'mean_extra_delay_hours':avg_delay,'break_even_delay_rate':saving/avg_delay if avg_delay>0 else np.nan})
            for key in ['Регрессия','Лес','Бустинг']:
                a=key+' без погоды';c=key+' + погода';delta=b[a]-b[c];lo,hi=np.percentile(delta,[2.5,97.5])
                paired.append({'zone':zone,'window_hours':window,'min_lead_hours':lead,'model':key,
                    'weather_gain_currency':means[a]-means[c],'CI_low':lo,'CI_high':hi,
                    'weather_gain_pct':100*(1-means[c]/means[a]) if means[a]>0 else np.nan})
        for (phase,window,lead,method),g in all_data.groupby(['period','window_hours','min_lead_hours','method']):
            dates=pd.to_datetime(g.origin)
            for freq in ['M','Q']:
                for bucket,ids in pd.Series(np.arange(len(g)),index=dates.dt.to_period(freq).to_numpy()).groupby(level=0):
                    chunk=g.iloc[ids.to_numpy()];base=chunk.base_cost.mean();cost=chunk.cost.mean()
                    periods.append({'zone':zone,'period':phase,'window_hours':window,'min_lead_hours':lead,'method':method,
                      'frequency':freq,'bucket':str(bucket),'cases':len(chunk),'cost':cost,
                      'saving_currency':base-cost,'saving_pct':100*(1-cost/base) if base>0 else np.nan})
        for phase in ['validation','test']:
            h=pd.read_parquet(OUT/f'history_cases_{zone}_{phase}.parquet')
            for (window,lead,method),g in h.groupby(['window_hours','min_lead_hours','method']):
                base=g.base_cost.mean();cost=g.cost.mean()
                history.append({'zone':zone,'period':phase,'window_hours':window,'min_lead_hours':lead,'method':method,
                                'cases':g.origin.nunique(),'cost':cost,'saving_pct':100*(1-cost/base) if base>0 else np.nan})
        forecast.append(pd.read_csv(OUT/f'forecast_metrics_{zone}.csv'));timings.append(pd.read_csv(OUT/f'timings_{zone}.csv'))
        print('Summarized',zone,flush=True)
    for name,rows in [('planning_metrics',metrics),('selected_policies',selected),('paired_weather_effect',paired),('seasonal_results',periods),('excluded_origins',exclusions),('history_planning',history)]:
        pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)
    pd.concat(forecast,ignore_index=True).to_csv(OUT/'forecast_metrics.csv',index=False)
    pd.concat(timings,ignore_index=True).to_csv(OUT/'timings.csv',index=False)
    pd.concat([pd.read_csv(OUT/f'coverage_{z}.csv') for z in zones],ignore_index=True).to_csv(OUT/'coverage.csv',index=False)
    print('Completed summary',flush=True)

if __name__=='__main__':run()
