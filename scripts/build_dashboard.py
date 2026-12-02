"""Сборка автономного дашборда из единого среза результатов, без обучения."""
import html
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import plotly.graph_objects as go
import plotly.offline
from plotly.subplots import make_subplots
from src import models

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
def read(name):return pd.read_csv(R/(name+'.csv'),index_col=0)
def build():
    meta=json.loads((R/'analysis.json').read_text());end=meta['data_end']
    data={m:models.load_market(m,full_history=True) for m in models.MARKETS}
    recent={m:d[d.date>='2025-01-01'] for m,d in data.items()}
    selected=read('selected_metrics');metrics=read('metrics');parts=[]
    def add(title,text,fig,height=460):
        fig.update_layout(template='plotly_white',height=height,margin={'l': 60,'r': 25,'t': 35,'b': 70},legend={'orientation': 'h'})
        parts.append(f'<section><h2>{html.escape(title)}</h2><p>{html.escape(text)}</p>'+fig.to_html(full_html=False,include_plotlyjs=False)+'</section>')
    fig=go.Figure()
    for m,d in recent.items():
        if 'load' in d:
            profile=d.groupby('hour')['load'].mean()/d['load'].mean()
            fig.add_scatter(x=profile.index,y=profile.values,name=m,mode='lines')
    fig.update_xaxes(title='местный час');fig.update_yaxes(title='нагрузка / средняя периода')
    add('1. Суточные закономерности энергопотребления','Германия: фактическая нагрузка из Energy-Charts (ночной минимум в 03:00, утренний и вечерний пики, снижение в выходные на 16,2% и в праздники на 19,9%). Россия: средняя мощность по плановым объёмам РСВ АТС в местном времени каждой зоны (минимум в 03:00, в Сибири сглаженный профиль из-за базовой промышленной нагрузки).',fig)
    fig=go.Figure()
    for m,d in recent.items():
        v=d.groupby('hour').price.mean()/d.price.mean();fig.add_scatter(x=v.index,y=v.values,name=m,mode='lines')
    fig.update_xaxes(title='местный час');fig.update_yaxes(title='средняя цена часа / средняя периода')
    add('2. Суточный профиль цены','Нормирование на среднюю всего периода позволяет сопоставить форму суточной кривой при наличии близких к нулю и отрицательных цен. В Германии солнечная генерация формирует дневной минимум (10:00–16:00), тогда как в России дешёвое окно приходится на ночные часы (01:00–08:00 местного времени).',fig)
    for n,col,label in [(3,'dow','день недели'),(4,'month','месяц')]:
        fig=go.Figure()
        for i,(m,d) in enumerate(recent.items()):
            t=d.pivot_table(index=col,columns='hour',values='price')/d.price.mean()
            labels=['пн','вт','ср','чт','пт','сб','вс'] if col=='dow' else list(t.index)
            fig.add_heatmap(x=t.columns,y=labels,z=t.values,colorscale='Blues_r',visible=i==0,name=m,
                            colorbar={'title': 'цена / средняя'},hovertemplate='%{y}, %{x}:00: %{z:.2f}<extra>'+m+'</extra>')
        buttons=[{'label': m,'method': 'update','args': [{'visible':[i==j for j in range(len(recent))]}]} for i,m in enumerate(recent)]
        fig.update_layout(updatemenus=[{'buttons': buttons,'x': 0,'y': 1.15}]);fig.update_xaxes(title='местный час');fig.update_yaxes(title=label)
        add(f'{n}. Календарная структура цены: {label}','Выберите рынок. Тепловая карта показывает совместное влияние суточного ритма и календарного периода по '+end+'.',fig)
    fig=go.Figure()
    for m,d in recent.items():
        groups=pd.qcut(d['wind_speed_100m'],10,duplicates='drop');v=d.groupby(groups,observed=True).price.mean()
        fig.add_scatter(x=[x.mid for x in v.index],y=v.values/d.price.mean(),name=m,mode='lines+markers')
    fig.update_xaxes(title='ветер на 100 м, км/ч');fig.update_yaxes(title='цена / средняя периода')
    add('5. Связь погоды и цены','Средняя цена по децилям скорости ветра. В Германии, Литве и южной Швеции рост ветровой и солнечной выработки снижает остаточную нагрузку (ρ = −0,76 между долей ВИЭ и ценой в Германии), тогда как в ценовых зонах России с преобладанием ТЭС и ГЭС влияние ветра минимально.',fig)
    fig=go.Figure()
    for key,m in [('de','Германия'),('ru','Россия: Европа и Урал')]:
        k=meta['cluster_k'][key]
        from sklearn.cluster import KMeans
        from src.analysis import cluster_shapes
        tr,_=models.split(models.load_market(m),m);shape=cluster_shapes(tr)
        km=KMeans(n_clusters=k,n_init=10,random_state=0).fit(shape)
        for i,row in enumerate(km.cluster_centers_):fig.add_scatter(x=list(range(24)),y=row,name=f'{m}: тип {i+1}',mode='lines')
    fig.update_yaxes(title='стандартизованная цена');fig.update_xaxes(title='местный час')
    add('6. Типы суток','Число кластеров выбрано по силуэту на обучении среди k=2…6. В Германии выделяются солнечный дневной профиль (тип 1) и пасмурный зимний профиль с ночным минимумом (тип 2), где гибкий выбор окна даёт наибольшую экономию.',fig)
    fig=go.Figure()
    for m,g in metrics.groupby('рынок',sort=False):fig.add_scatter(x=g['метод'],y=g['совпадение часов блока, %'],name=m,mode='markers+lines')
    fig.update_yaxes(title='пересечение с оптимальным шестичасовым блоком, %')
    add('7. Качество непрерывного блока','Сопоставление моделей по доле совпадения выбранного шестичасового окна с фактическим оптимумом суток. Полная сводка метрик приведена в таблице ниже.',fig)
    cols=['рынок','метод','MAE','угадано окон, %','совпадение часов блока, %','экономия к постоянному графику, %']
    parts.append('<section><h2>Все методы на тесте</h2><div class="scroll">'+metrics[cols].round(2).rename(columns={'угадано окон, %':'точность 6 отдельных часов, %'}).to_html(index=False,border=0)+'</div></section>')
    fig=make_subplots(rows=1,cols=5,subplot_titles=[m.replace('Россия: ','').replace('Швеция-4 (юг)','Швеция SE4') for m in selected['рынок']])
    for col,(_,r) in enumerate(selected.iterrows(),1):
        fig.add_bar(x=['фикс.','метод','известны'],y=[r['стоимость: постоянный график'],r['стоимость: по прогнозу'],r['стоимость: идеальный выбор']],showlegend=False,row=1,col=col)
        fig.update_yaxes(title_text='руб.' if 'Россия' in r['рынок'] else 'евро',row=1,col=col)
    add('8. Стоимость одинакового объёма работы','Рекомендуемый метод для каждого рынка выбран на многосезонной валидации 01.01–30.09.2025 по стоимости непрерывного шестичасового блока.',fig)
    cols=['рынок','метод','экономия к постоянному графику, %','CI 2.5%','CI 97.5%','добавка к базовому правилу, п.п.']
    parts.append('<section><h2>Результаты выбранных методов</h2><div class="scroll">'+selected[cols].round(2).to_html(index=False,border=0)+'</div><p>Доверительные интервалы: парный блочный bootstrap (блок 7 суток, 1000 повторов).</p></section>')
    b=read('bollinger_daily').iloc[-180:];fig=go.Figure()
    for c,label in [('lower','нижняя граница'),('upper','верхняя граница'),('price','средняя цена суток')]:fig.add_scatter(x=b.index,y=b[c],name=label,mode='lines')
    fig.update_yaxes(title='евро/МВт·ч')
    add('9. Изменчивость цены Германии','Коридор Боллинджера по 20 прошлым суточным средним ± 2σ выделяет дни резкой смены ценового режима (8,9% суток с 2025 г.), в которые ошибка прогноза цены возрастает почти вдвое.',fig)
    ov=read('zones_overview').sort_values('потолок экономии, %');fig=go.Figure()
    for c in ['потолок экономии, %','экономия базового правила, %']:fig.add_bar(y=ov.index,x=ov[c],orientation='h',name=c)
    fig.update_xaxes(title='изменение переменной энергетической стоимости, %')
    add('10. Сравнение 26 европейских торговых зон (внутрисуточный спред)','Потенциал снижения переменной энергетической стоимости при переносе 6-часового блока внутри одних суток в 26 европейских торговых зонах зависит от внутрисуточной амплитуды цен и структуры генерации.',fig,height=820)
    adv_pm=pd.read_csv(R/'advance'/'planning_metrics.csv')
    adv_sub=adv_pm[(adv_pm.window_hours==72)&(adv_pm.min_lead_hours==24)]
    adv_piv=adv_sub.pivot(index='zone',columns='method',values='saving_vs_annual_pct').sort_values('Бустинг + погода')
    fig=go.Figure()
    for c in ['Квартальное','Среднее 4 недель','Бустинг без погоды','Бустинг + погода']:
        fig.add_bar(y=adv_piv.index,x=adv_piv[c],orientation='h',name=c)
    fig.update_xaxes(title='экономия относительно годового расписания, % (подготовка 24 ч, дедлайн 72 ч)')
    add('11. Заблаговременное многодневное планирование на 28 зонах (вклад погоды и дедлайна)','Сравнение сезонного (квартального) расписания, простого 4-недельного правила, градиентного бустинга без погоды и с архивным прогнозом погоды (Open-Meteo Previous Runs) при времени подготовки 24 ч и дедлайне 72 ч.',fig,height=860)
    summary='; '.join(f"{r['рынок']}: {r['экономия к постоянному графику, %']:.2f}% ({r['метод']})" for _,r in selected.iterrows())
    page='''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Закономерности энергопотребления и выбор времени запуска</title><style>
body{font:15px/1.5 Arial,sans-serif;background:#f4f6f8;color:#182330;margin:0}main{max-width:1180px;margin:auto;padding:28px 20px}h1{font-size:28px;line-height:1.25}h2{font-size:21px}section,.intro{background:white;border:1px solid #dce2e8;border-radius:8px;padding:20px;margin:18px 0}p{max-width:1050px;color:#425466}.scroll{overflow:auto}table{border-collapse:collapse;font-size:12px}th,td{border-bottom:1px solid #dde3e9;padding:8px;text-align:left}th{background:#edf2f7}a{color:#2366a4}</style><script>'''+plotly.offline.get_plotlyjs()+'''</script></head><body><main><h1>Закономерности энергопотребления и выбор времени запуска</h1><div class="intro"><p>Срез данных по '''+end+'''. Проверка моделей: 01.10.2025 — '''+end+'''. Фиксированная задача: суммарная мощность 1 МВт на границе учёта, шесть непрерывных физических часов, одинаковая энергия и срок при каждом расписании.</p><p><strong>'''+html.escape(summary)+'''</strong></p><p>Экономия относится к переменной энергетической составляющей при договоре, передающем почасовую цену. Она не равна прибыли или снижению полного счёта. Перенос допустим, если сохраняет полезный объём работы; при вытеснении другой прибыльной работы требуется отдельный расчёт. Погода — ретроспективный реанализ, оптимистичный сценарий. Гипотеза не подтверждена универсально для всех рынков и метрик.</p></div>'''+''.join(parts)+'''<p>Источники: Energy-Charts, АТС, Open-Meteo, Eurostat, Nager.Date, Google News. Историческая сверка: OPSD. <a href="https://github.com/Isnob/tobd-coursework">Репозиторий проекта</a>.</p></main></body></html>'''
    path=ROOT/'dashboard.html';path.write_text(page);print(path,'разделов',len(parts));return path
if __name__=='__main__':build()
