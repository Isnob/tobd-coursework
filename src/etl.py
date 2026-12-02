"""Этап 2.3: загрузка, очистка, разметка новостей, слияние и сохранение данных.

Функции используются в ноутбуке 02_data_preparation.ipynb.
Этот же файл — скрипт обновления базы за новый период:

    python etl.py 2026-10-01 2026-10-23
"""
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
import truststore

# проверять сертификаты по системному хранилищу: сайт АТС подписан российским УЦ (Минцифры),
# которого нет во встроенном наборе сертификатов Python
truststore.inject_into_ssl()

DB = str(Path(__file__).resolve().parents[1] / 'data' / 'energy.db')
# 5 крупнейших центров потребления Германии: город → (широта, долгота)
CITIES = {'Berlin': (52.52, 13.41), 'Hamburg': (53.55, 9.99), 'Munich': (48.14, 11.58),
          'Frankfurt': (50.11, 8.68), 'Cologne': (50.94, 6.96)}
# крупные города двух ценовых зон оптового рынка России
CITIES_RU = {'Moscow': (55.76, 37.62), 'Saint Petersburg': (59.94, 30.31), 'Yekaterinburg': (56.84, 60.61),
             'Nizhny Novgorod': (56.33, 44.00), 'Rostov-on-Don': (47.22, 39.72),
             'Novosibirsk': (55.03, 82.92), 'Krasnoyarsk': (56.01, 92.87), 'Irkutsk': (52.29, 104.28)}
SIBERIA = ['Novosibirsk', 'Krasnoyarsk', 'Irkutsk']
RU_START = '2023-12-01'  # публичный архив отчётов АТС начинается с декабря 2023 г.
# дополнительные зоны Европы, где положение «дешёвого окна» сильно меняется день ото дня
EXTRA_ZONES = {
    'LT': {'country': 'LT', 'tz': 'Europe/Vilnius',
           'cities': {'Vilnius': (54.69, 25.28), 'Kaunas': (54.90, 23.90), 'Klaipeda': (55.71, 21.13)}},
    'SE4': {'country': 'SE', 'tz': 'Europe/Stockholm',
            'cities': {'Malmo': (55.60, 13.00), 'Helsingborg': (56.05, 12.69), 'Kristianstad': (56.03, 14.16),
                       'Karlskrona': (56.16, 15.59)}},
}
EXTRA_START = '2023-01-01'  # после энергокризиса


def get(url, params=None, refresh=False):
    """HTTP-кэш сохраняет воспроизводимый срез; ETL_OFFLINE=1 запрещает сеть."""
    key = hashlib.sha256(json.dumps([url, params], sort_keys=True).encode()).hexdigest()
    path = Path(__file__).resolve().parents[1] / 'data' / 'http_cache' / (key + '.bin')
    if path.exists() and (not refresh or os.environ.get('ETL_OFFLINE') == '1'):
        r = requests.Response()
        r.status_code, r._content, r.encoding, r.url = 200, path.read_bytes(), 'utf-8', url
        return r
    if os.environ.get('ETL_OFFLINE') == '1':
        raise RuntimeError(f'Нет сохранённого ответа для {url}, параметры {params}')
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers={'User-Agent': 'Mozilla/5.0'}, timeout=90)
            r.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.content)
            return r
        except requests.RequestException as exc:
            last_error = str(exc)
            if attempt < 2:
                time.sleep(3 * (attempt + 1))
    raise RuntimeError(f'Не удалось загрузить {url}: {last_error}')


# ---------- Загрузка ----------

def load_price(start, end):
    """Цена рынка на сутки вперёд, зона DE-LU, EUR/МВт·ч."""
    d = get('https://api.energy-charts.info/price', {'bzn': 'DE-LU', 'start': start, 'end': end}).json()
    return pd.Series(d['price'], index=pd.to_datetime(d['unix_seconds'], unit='s', utc=True), name='price')


def load_power(start, end):
    """Генерация по типам станций и потребление в Германии, МВт."""
    d = get('https://api.energy-charts.info/public_power', {'country': 'de', 'start': start, 'end': end}).json()
    data = {t['name']: t['data'] for t in d['production_types']}
    return pd.DataFrame(data, index=pd.to_datetime(d['unix_seconds'], unit='s', utc=True)).astype(float)


def load_weather(start, end, cities=CITIES):
    """Почасовая погода в крупных городах (по умолчанию — 5 городов Германии).
    Ответы сохраняются в data/weather: у Open-Meteo есть дневной лимит запросов."""
    # берём на день раньше: сутки по Берлину начинаются в 23:00 UTC предыдущего дня
    day_before = str(pd.Timestamp(start).date() - pd.Timedelta(days=1))
    frames = []
    for city, (lat, lon) in cities.items():
        path = Path(f'data/weather/{city}_{day_before}_{end}.json')
        if not path.exists():
            r = get('https://archive-api.open-meteo.com/v1/archive', {
                'latitude': lat, 'longitude': lon, 'start_date': day_before, 'end_date': end,
                'hourly': 'temperature_2m,wind_speed_100m,shortwave_radiation,cloud_cover,weather_code'})
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(r.text)
        d = json.loads(path.read_text())
        frames.append(pd.DataFrame(d['hourly']).assign(city=city))
    weather = pd.concat(frames, ignore_index=True)
    weather['time'] = pd.to_datetime(weather['time'], utc=True)
    return weather


def load_holidays(start, end, country='DE'):
    """Государственные праздники страны; global = True — праздник во всей стране."""
    frames = []
    for year in range(int(start[:4]), int(end[:4]) + 1):
        frames.append(pd.DataFrame(get(f'https://date.nager.at/api/v3/PublicHolidays/{year}/{country}').json()))
    return pd.concat(frames, ignore_index=True)[['date', 'localName', 'global']]


def load_eurostat(start, end):
    """Помесячное производство электроэнергии в Германии по видам топлива, ГВт·ч (XML)."""
    url = 'https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/nrg_cb_pem/M.TOTAL+CF+RA100+RA300+RA400.GWH.DE'
    # Eurostat публикует данные с задержкой, поэтому берём с запасом — с года раньше начала и до последнего месяца
    year_before = str(int(start[:4]) - 1) + start[4:7]
    xml = get(url, {'startPeriod': year_before}).text
    fuels = {'TOTAL': 'total', 'CF': 'fossil', 'RA100': 'hydro', 'RA300': 'wind', 'RA400': 'solar'}
    rows = []
    # Series — ряд одного вида топлива, Obs — его значения по месяцам
    for series in ET.fromstring(xml).findall('.//{*}Series'):
        key = {v.get('id'): v.get('value') for v in series.findall('{*}SeriesKey/{*}Value')}
        for obs in series.findall('{*}Obs'):
            rows.append({'month': obs.find('{*}ObsDimension').get('value'),
                         'fuel': fuels[key['siec']],
                         'gwh': float(obs.find('{*}ObsValue').get('value'))})
    return pd.DataFrame(rows).pivot(index='month', columns='fuel', values='gwh')


def load_generation_mix(countries, start, end):
    """Структура производства электроэнергии по странам за период (XML Eurostat):
    доли ветра, солнца, гидро, ископаемого топлива и атома в общем производстве."""
    url = ('https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/nrg_cb_pem/'
           'M.TOTAL+CF+N9000+RA100+RA300+RA400.GWH.' + '+'.join(countries))
    xml = get(url, {'startPeriod': start[:7], 'endPeriod': end[:7]}).text
    fuels = {'TOTAL': 'total', 'CF': 'fossil', 'N9000': 'nuclear', 'RA100': 'hydro', 'RA300': 'wind', 'RA400': 'solar'}
    rows = []
    for series in ET.fromstring(xml).findall('.//{*}Series'):
        key = {v.get('id'): v.get('value') for v in series.findall('{*}SeriesKey/{*}Value')}
        for obs in series.findall('{*}Obs'):
            rows.append({'country': key['geo'], 'fuel': fuels[key['siec']], 'gwh': float(obs.find('{*}ObsValue').get('value'))})
    total = pd.DataFrame(rows).pivot_table(index='country', columns='fuel', values='gwh', aggfunc='sum')
    return total.drop(columns='total').div(total['total'], axis=0)     # доли от общего производства


def load_news(start, end, refresh=False):
    """Заголовки Google News помесячно по трём запросам.
    Каждый ответ сохраняется в data/news, чтобы при повторном запуске не скачивать заново."""
    queries = {'strompreis': 'Strompreis', 'negative_preise': '"negative Strompreise"',
               'gaspreis': 'Gaspreis Strompreis'}
    frames = []
    for name, query in queries.items():
        # Google отдаёт не больше 100 статей на запрос, поэтому спрашиваем по месяцу
        first_month = pd.Timestamp(start).replace(day=1)   # месяц, в который попадает начало периода
        for month in pd.date_range(first_month, end, freq='MS'):
            path = Path(f'data/news/{name}/{month:%Y-%m}.xml')
            current_month = month >= pd.Timestamp.today().normalize().replace(day=1)  # ещё не закончился
            if refresh or current_month or not path.exists():
                next_month = month + pd.offsets.MonthBegin()
                q = f'{query} after:{month:%Y-%m-%d} before:{next_month:%Y-%m-%d}'
                r = get('https://news.google.com/rss/search', {'q': q, 'hl': 'de', 'gl': 'DE', 'ceid': 'DE:de'}, refresh=refresh or current_month)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(r.text)
                time.sleep(1)  # пауза, чтобы Google не заблокировал
            text = path.read_text()
            if '<item>' in text:  # в некоторых месяцах по запросу ничего нет
                frames.append(pd.read_xml(StringIO(text), xpath='//item')[['title', 'source', 'pubDate', 'link']])
    return pd.concat(frames, ignore_index=True)


def load_opsd():
    """Цена и потребление DE-LU из базы OPSD (SQLite), 10.2018 – 09.2020 — для сверки."""
    if not Path('data/opsd.sqlite').exists():  # база скачивается один раз (226 МБ)
        Path('data').mkdir(exist_ok=True)
        urllib.request.urlretrieve('https://data.open-power-system-data.org/time_series/2020-10-06/time_series.sqlite',
                                   'data/opsd.sqlite')
    con = sqlite3.connect('data/opsd.sqlite')
    opsd = pd.read_sql('''
        SELECT utc_timestamp AS time, DE_LU_price_day_ahead AS price,
               DE_load_actual_entsoe_transparency AS load
        FROM time_series_60min_singleindex
        WHERE DE_LU_price_day_ahead IS NOT NULL''', con)
    con.close()
    opsd['time'] = pd.to_datetime(opsd['time'], utc=True)
    return opsd.set_index('time')


def load_russia(start, end):
    """Россия, РСВ (АТС): плановые объёмы МВт·ч за час и цена покупки.
    Файлы сохраняются в data/ats, чтобы при повторном запуске не скачивать заново."""
    start = max(pd.Timestamp(start), pd.Timestamp(RU_START))
    frames = []
    for day in pd.date_range(start, end, freq='D'):
        path = Path(f'data/ats/{day:%Y%m%d}.xls')
        if not path.exists():
            page = get('https://www.atsenergo.ru/nreport', {'rname': 'trade_zsp', 'rdate': f'{day:%Y%m%d}'}).text
            fid = re.search(r'fid=([0-9A-F]+)&amp;region=eur', page)   # ссылка на файл отчёта за день
            if not fid:
                continue                                               # отчёт за день не опубликован
            for attempt in range(3):
                content = get('https://www.atsenergo.ru/nreport', {'fid': fid.group(1), 'region': 'eur'}).content
                if content.startswith(b'\xd0\xcf\x11\xe0'):  # сигнатура файла Excel (.xls)
                    break
                time.sleep(30)  # вместо файла пришла страница «Раздел временно недоступен» — ждём и повторяем
            else:
                continue        # файл за этот день так и не удалось получить
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            time.sleep(0.5)
        raw = pd.read_excel(path, header=None, skiprows=6, engine='calamine').dropna(subset=[0])
        # 2–6: план производства по типам; 44: полный план потребления; 47: средневзвешенная цена покупки.
        frames.append(pd.DataFrame({
            'zsp': raw[0], 'time': day.tz_localize('Europe/Moscow') + pd.to_timedelta(raw[1].astype(int), unit='h'),
            'hydro': raw[2], 'nuclear': raw[3], 'thermal': raw[4], 'solar': raw[5], 'wind': raw[6],
            'load': raw[44], 'price': raw[47]}))
    ru = pd.concat(frames, ignore_index=True)
    ru['time'] = ru['time'].dt.tz_convert('UTC')
    return ru


# ---------- Очистка ----------

POWER_COLUMNS = {  # нужные ряды генерации и их короткие имена
    'Load': 'load', 'Residual load': 'residual_load', 'Renewable share of load': 'res_share',
    'Solar': 'solar', 'Wind onshore': 'wind_onshore', 'Wind offshore': 'wind_offshore',
    'Fossil gas': 'gas', 'Fossil brown coal / lignite': 'lignite', 'Fossil hard coal': 'hard_coal',
    'Nuclear': 'nuclear', 'Biomass': 'biomass', 'Hydro Run-of-River': 'hydro',
    'Cross border electricity trading': 'net_import',
}


def clean_price(price):
    # с 01.10.2025 цена публикуется каждые 15 минут — приводим весь ряд к часу
    return price.resample('h').mean()


def clean_power(power):
    power = power.resample('h').mean()  # 15 минут → час
    # reindex создаёт пустым столбец, которого нет в выгрузке: после закрытия АЭС ряда Nuclear может не быть
    power = power.reindex(columns=list(POWER_COLUMNS)).rename(columns=POWER_COLUMNS)
    power['nuclear'] = power['nuclear'].fillna(0)  # АЭС закрыты 15.04.2023 — выработка 0 МВт
    return power


def clean_weather(weather):
    """Погода по зоне: среднее по 5 городам.
    Код WMO — категория, не шкала опасности; берём моду (при ничьей меньший код)."""
    zone = weather.drop(columns='city').groupby('time').mean()
    zone['weather_code'] = weather.groupby('time')['weather_code'].agg(lambda s: s.mode().iloc[0] if s.notna().any() else float('nan'))
    return zone


# ---------- Новости: очистка и разметка ----------

TOPICS = {  # тема → слова; тема выбирается по первому совпадению
    'газ': ['gas'],
    'ВИЭ и отрицательные цены': ['negativ', 'solar', 'photovoltaik', 'wind', 'erneuerbar', 'ökostrom'],
    'биржа': ['börse', 'großhandel', 'day-ahead', 'spotmarkt', 'epex'],
    'регулирование': ['netzentgelt', 'umlage', 'steuer', 'regierung', 'gesetz', 'reform', 'habeck'],
    'тарифы для потребителей': ['tarif', 'anbieter', 'haushalt', 'verbraucher', 'kunden', 'rechnung'],
}
UP = ['steig', 'teuer', 'rekord', 'explo', 'anstieg', 'verdoppel', 'höher', 'hoch']     # рост цен
DOWN = ['sink', 'günstig', 'billig', 'fällt', 'fallen', 'niedrig', 'negativ', 'sparen']  # снижение цен


def topic_of(title):
    for topic, words in TOPICS.items():
        if any(word in title for word in words):
            return topic
    return 'прочее'


def signal_of(title):
    """+1 — заголовок о росте цен, −1 — о снижении, 0 — нейтральный."""
    up = sum(word in title for word in UP)
    down = sum(word in title for word in DOWN)
    if up > down:
        return 1
    if down > up:
        return -1
    return 0


def annotate_news(news):
    news = news.copy()
    news['title'] = news['title'].str.rsplit(' - ', n=1).str[0]   # убираем « - Издание» в конце
    news = news.drop_duplicates(['title', 'source'])               # статья могла найтись по разным запросам
    lower = news['title'].str.lower()
    news = news[lower.str.contains('strom|energie|gas|preis')]    # только релевантные заголовки
    news['topic'] = news['title'].str.lower().apply(topic_of)
    news['price_signal'] = news['title'].str.lower().apply(signal_of)
    time_utc = pd.to_datetime(news['pubDate'], format='%a, %d %b %Y %H:%M:%S GMT', utc=True)
    news['date'] = time_utc.dt.tz_convert('Europe/Berlin').dt.strftime('%Y-%m-%d')
    return news[['date', 'source', 'title', 'topic', 'price_signal', 'link']]


# ---------- Слияние ----------

def build_dataset(price, power, weather, holidays, eurostat, news):
    df = price.to_frame().join(power).join(weather)  # почасовые данные; остаются часы, где есть цена

    # ключи для дневных и месячных источников — по берлинскому времени
    local = df.index.tz_convert('Europe/Berlin')
    df['date'] = local.strftime('%Y-%m-%d')
    df['month'] = local.strftime('%Y-%m')

    # праздники: день → все часы дня
    federal = holidays.loc[holidays['global'], 'date']
    df['is_holiday'] = df['date'].isin(federal)

    # Eurostat: доля ВИЭ за месяц → все часы месяца
    res_share = (eurostat['wind'] + eurostat['solar'] + eurostat['hydro']) / eurostat['total']
    # месяцы, которые Eurostat ещё не опубликовал, — значение того же месяца прошлого года (доля ВИЭ зависит от сезона)
    same_month_last_year = (pd.to_datetime(df['month']) - pd.DateOffset(years=1)).dt.strftime('%Y-%m')
    df['eu_res_share'] = df['month'].map(res_share).fillna(same_month_last_year.map(res_share))

    # новости: число и средний сигнал за день → все часы дня; дни без новостей — 0
    daily = news.groupby('date').agg(news_count=('title', 'count'), news_signal=('price_signal', 'mean'))
    df = df.join(daily, on='date')
    df[['news_count', 'news_signal']] = df[['news_count', 'news_signal']].fillna(0)

    df.index.name = 'time'
    return df.reset_index()


def build_russia(ru, weather, holidays):
    """Россия: 20 зон свободного перетока → 2 ценовые зоны, плюс погода и праздники."""
    ru = ru.copy()
    ru[['hydro', 'nuclear', 'thermal', 'solar', 'wind']] = ru[['hydro', 'nuclear', 'thermal', 'solar', 'wind']].fillna(0)
    ru['price_zone'] = 'Европа и Урал'
    ru.loc[ru['zsp'].str.startswith('FZSB'), 'price_zone'] = 'Сибирь'   # FZSB… — зоны Сибири
    ru['cost'] = ru['price'] * ru['load']                               # для цены, взвешенной по потреблению
    df = ru.groupby(['price_zone', 'time'])[['load', 'cost', 'hydro', 'nuclear', 'thermal', 'solar', 'wind']].sum()
    df['price'] = df.pop('cost') / df['load']

    # погода: среднее по городам своей ценовой зоны
    weather = weather.copy()
    weather['price_zone'] = 'Европа и Урал'
    weather.loc[weather['city'].isin(SIBERIA), 'price_zone'] = 'Сибирь'
    zone_weather = weather.drop(columns='city').groupby(['price_zone', 'time']).mean()
    zone_weather['weather_code'] = weather.groupby(['price_zone', 'time'])['weather_code'].agg(lambda s: s.mode().iloc[0] if s.notna().any() else float('nan'))
    df = df.join(zone_weather).reset_index()

    # торги на рынке идут по московскому времени — дата и праздники тоже по Москве
    df['date'] = df['time'].dt.tz_convert('Europe/Moscow').dt.strftime('%Y-%m-%d')
    df['is_holiday'] = df['date'].isin(holidays.loc[holidays['global'], 'date'])
    return df


def build_zone(zone, start, end):
    """Дополнительная зона: цена (Energy-Charts) + погода по городам зоны + праздники страны."""
    info = EXTRA_ZONES[zone]
    d = get('https://api.energy-charts.info/price', {'bzn': zone, 'start': start, 'end': end}).json()
    price = pd.Series(d['price'], index=pd.to_datetime(d['unix_seconds'], unit='s', utc=True), name='price')
    df = clean_price(price).to_frame().join(clean_weather(load_weather(start, end, info['cities'])))
    holidays = load_holidays(start, end, info['country'])
    df['date'] = df.index.tz_convert(info['tz']).strftime('%Y-%m-%d')
    df['is_holiday'] = df['date'].isin(holidays.loc[holidays['global'], 'date'])
    df['zone'] = zone
    df.index.name = 'time'
    return df.reset_index()


# ---------- Хранение и обновление ----------

def save(df, table, start, end):
    """Записывает данные в таблицу; старые строки за этот же период удаляются,
    поэтому повторный запуск не создаёт дублей."""
    df = df[df['date'].between(start, end)].copy()
    if df.empty:
        raise ValueError(f'Пустой набор {table}: существующие данные не изменены')
    keys = {'hourly': ['time'], 'hourly_ru': ['time', 'price_zone'],
            'hourly_eu': ['time', 'zone'], 'news': ['date', 'source', 'title']}[table]
    if df.duplicated(keys).any():
        raise ValueError(f'Дубликаты ключей в {table}')
    con = sqlite3.connect(DB)
    if con.execute('SELECT 1 FROM sqlite_master WHERE name = ?', (table,)).fetchone():  # таблица уже есть
        con.execute(f'DELETE FROM {table} WHERE date BETWEEN ? AND ?', (start, end))
    df.to_sql(table, con, if_exists='append', index=False)
    con.commit()
    con.close()


def update(start, end):
    """Полный цикл за период: загрузка → очистка → слияние → запись в базу."""
    news = annotate_news(load_news(start, end, refresh=True))
    news = news[news['date'].between(start, end)]  # выдача помесячная — оставляем только дни периода
    dataset = build_dataset(clean_price(load_price(start, end)),
                            clean_power(load_power(start, end)),
                            clean_weather(load_weather(start, end)),
                            load_holidays(start, end),
                            load_eurostat(start, end),
                            news)
    save(dataset, 'hourly', start, end)
    save(news, 'news', start, end)
    ru_start = max(start, RU_START)  # данные по России есть только с декабря 2023 г.
    russia = build_russia(load_russia(ru_start, end), load_weather(ru_start, end, CITIES_RU), load_holidays(ru_start, end, 'RU'))
    save(russia, 'hourly_ru', start, end)
    zones_start = max(start, EXTRA_START)
    zones = pd.concat([build_zone(zone, zones_start, end) for zone in EXTRA_ZONES])
    save(zones, 'hourly_eu', zones_start, end)
    return dataset


if __name__ == '__main__':
    start, end = sys.argv[1], sys.argv[2]
    data = update(start, end)
    print(f'Записано {len(data)} часов за {start} – {end} в {DB}')
