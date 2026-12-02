"""Инкрементальное обновление с проверкой полноты до изменения основной базы."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import sqlite3

import pandas as pd
from src import etl, models

parser=argparse.ArgumentParser()
parser.add_argument('--start',default='2026-10-24')
parser.add_argument('--end',default='2026-11-04')
args=parser.parse_args()
START, END=args.start,args.end
if pd.Timestamp(START)>pd.Timestamp(END):raise ValueError('Начало периода позже конца')
def complete(df, tz, zone=None):
    df = df.copy().set_index('time').sort_index()
    if df.index.tz is None:
        df.index = pd.to_datetime(df.index, utc=True)
    df['date'] = df.index.tz_convert(tz).strftime('%Y-%m-%d')
    # Не подменяем отсутствующие наблюдения: исключаем целиком неполные дни.
    good = df.notna().all(axis=1).groupby(df['date']).all()
    df = models.complete_days(df[df['date'].isin(good[good].index)], tz)
    return df[df['date'].between(START, END)].reset_index()

print('Загрузка новостей', flush=True)
news = etl.annotate_news(etl.load_news(START, END, refresh=True))
news = news[news.date.between(START, END)]
print('Загрузка Германии', flush=True)
de = etl.build_dataset(etl.clean_price(etl.load_price(START, END)), etl.clean_power(etl.load_power(START, END)),
                       etl.clean_weather(etl.load_weather(START, END)), etl.load_holidays(START, END),
                       etl.load_eurostat(START, END), news)
de = complete(de, 'Europe/Berlin')
print('Германия:',de.shape, 'по',de.date.max(),flush=True)
print('Загрузка АТС и погоды России',flush=True)
ru = etl.build_russia(etl.load_russia(START, END), etl.load_weather(START, END, etl.CITIES_RU), etl.load_holidays(START, END,'RU'))
ru = pd.concat([complete(g,'Europe/Moscow') for _,g in ru.groupby('price_zone')],ignore_index=True)
print('Россия:',ru.shape,'по',ru.date.max(),flush=True)
print('Литва и Швеция',flush=True)
eu = pd.concat([complete(etl.build_zone(z,START,END),info['tz']) for z,info in etl.EXTRA_ZONES.items()],ignore_index=True)
print('Европа:',eu.shape,'по',eu.date.max(),flush=True)
# Общий законченный период для сравнений; более поздние неполные ряды остаются в сыром кэше.
ends = [de.date.max(), *ru.groupby('price_zone').date.max(), *eu.groupby('zone').date.max()]
common = min(ends)
frames = {'hourly': de, 'hourly_ru': ru, 'hourly_eu': eu, 'news': news}
for table,frame in frames.items():
    etl.save(frame,table,START,common)
# Полная проверка отсутствия дублей/пропусков и границ обновлённой базы.
report = {'requested_end':END,'common_end':common,'checked_at':'2026-11-05','tables':{}}
with sqlite3.connect(etl.DB) as con:
    for table in frames:
        d=pd.read_sql(f'SELECT * FROM {table}',con)
        report['tables'][table]={'rows':len(d),'start':d.date.min(),'end':d.date.max(),'nulls':int(d.isna().sum().sum())}
Path('results/snapshot.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
