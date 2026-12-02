"""Оценка прогноза и планирования на полных местных сутках.

Утром D-horizon известны цены D-horizon; новости — за D-horizon-1.
Погодный реанализ служит только оптимистичным сценарием.
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DB = str(Path(__file__).resolve().parents[1] / 'data' / 'energy.db')
SPLIT = '2025-10-01'
WINDOW = 6
MARKETS = {
 'Германия': ("SELECT * FROM hourly", 'Europe/Berlin', '2023-01-01'),
 'Россия: Европа и Урал': ("SELECT * FROM hourly_ru WHERE price_zone = 'Европа и Урал'", 'Europe/Moscow', '2023-12-01'),
 'Россия: Сибирь': ("SELECT * FROM hourly_ru WHERE price_zone = 'Сибирь'", 'Asia/Krasnoyarsk', '2023-12-01'),
 'Литва': ("SELECT * FROM hourly_eu WHERE zone = 'LT'", 'Europe/Vilnius', '2023-01-01'),
 'Швеция-4 (юг)': ("SELECT * FROM hourly_eu WHERE zone = 'SE4'", 'Europe/Stockholm', '2023-01-01'),
}
CALENDAR = ['hour', 'dow', 'month', 'is_weekend', 'is_holiday']
WEATHER = ['temperature_2m', 'wind_speed_100m', 'shortwave_radiation', 'cloud_cover']
NEWS = ['news_count_lag', 'news_signal_lag']
LAGS = ['lag_day', 'lag_week', 'day_mean_lag', 'baseline']
_STATIC_CACHE = {}


def complete_days(df, tz):
    """Полные непрерывные UTC-сетки местных суток (23, 24 или 25 часов)."""
    keep = []
    for date, day in df.groupby('date', sort=True):
        start = pd.Timestamp(date, tz=tz)
        stop = (pd.Timestamp(date) + pd.Timedelta(days=1)).tz_localize(tz)
        expected = pd.date_range(start, stop, freq='h', inclusive='left').tz_convert('UTC')
        if day.index.is_unique and day.index.equals(expected):
            keep.append(date)
    return df[df['date'].isin(keep)].copy()


def load_market(market, full_history=False):
    query, tz, train_start = MARKETS[market]
    with sqlite3.connect(f'file:{DB}?mode=ro', uri=True) as con:
        df = pd.read_sql(query, con)
    df['time'] = pd.to_datetime(df['time'], utc=True)
    df = df.sort_values('time').set_index('time')
    local = df.index.tz_convert(tz)
    df['date'] = local.strftime('%Y-%m-%d')
    df['hour'], df['dow'], df['month'] = local.hour, local.dayofweek, local.month
    df['is_weekend'] = (df['dow'] >= 5).astype(int)
    df['is_holiday'] = df['is_holiday'].astype(int)
    df = complete_days(df, tz)
    # Ровно шесть часов; ничьи разрешаются по UTC-порядку.
    df['is_cheap'] = df.groupby('date')['price'].rank(method='first') <= WINDOW
    df.attrs['tz'] = tz
    if not full_history:
        cutoff = (pd.Timestamp(train_start) - pd.Timedelta(days=30)).strftime('%Y-%m-%d')
        df = df[df['date'] >= cutoff].copy()
    return df


def _past_hour(df, days, col='price'):
    """Тот же местный час days календарных дней назад.

    Осенние повторы усредняются; пропущенный весной час интерполируется
    внутри уже известного прошлого дня. Целевые цены не заполняются.
    """
    daily = df.pivot_table(index='date', columns='hour', values=col, aggfunc='mean').reindex(columns=range(24))
    daily = daily.interpolate(axis=1, limit_area='inside')
    past_dates = (pd.to_datetime(df['date']) - pd.Timedelta(days=days)).dt.strftime('%Y-%m-%d')
    keys = pd.MultiIndex.from_arrays([past_dates, df['hour']])
    return pd.Series(daily.stack().reindex(keys).to_numpy(), index=df.index)


def add_lags(df, horizon=1):
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError('horizon должен быть положительным целым числом суток')
    df = df.copy()
    df['lag_day'] = _past_hour(df, horizon)
    df['lag_week'] = _past_hour(df, 7 * ((horizon + 6) // 7))
    dates = (pd.to_datetime(df['date']) - pd.Timedelta(days=horizon)).dt.strftime('%Y-%m-%d')
    df['day_mean_lag'] = dates.map(df.groupby('date')['price'].mean()).to_numpy()
    past = pd.concat([_past_hour(df, horizon + k) for k in range(7)], axis=1)
    df['baseline'] = past.mean(axis=1).where(past.notna().all(axis=1))
    for col in ['load', 'residual_load', 'res_share', 'hydro', 'thermal']:
        if col in df:
            df[col + '_lag'] = _past_hour(df, horizon, col)
    if 'news_signal' in df:
        dates = (pd.to_datetime(df['date']) - pd.Timedelta(days=horizon + 1)).dt.strftime('%Y-%m-%d')
        daily = df.groupby('date')[['news_count', 'news_signal']].first()
        for col in daily:
            df[col + '_lag'] = dates.map(daily[col]).to_numpy()
    good = df[LAGS].notna().all(axis=1).groupby(df['date']).all()
    return df[df['date'].isin(good[good].index)].copy()


def split(df, market):
    start = MARKETS[market][2]
    return df[(df['date'] >= start) & (df['date'] < SPLIT)].copy(), df[df['date'] >= SPLIT].copy()


def make_models():
    arx_prep = ColumnTransformer(
        [('cat', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False), ['hour', 'dow', 'month']),
         ('drop_collinear', 'drop', ['is_weekend'])],
        remainder=StandardScaler(),
    )
    return {
      'Линейная регрессия с лагами (ARX)': make_pipeline(arx_prep, Ridge(alpha=1.0)),
      'Случайный лес': RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0),
      'Градиентный бустинг': HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0),
    }


def static_hours(d, first):
    """Местный час старта и ровно шесть физических часов.

    Пропущенный весной старт переносится на следующий существующий час;
    при осеннем повторе берётся первый. Объём энергии остаётся неизменным.
    """
    chosen = pd.Series(False, index=d.index)
    for _, day in d.groupby('date', sort=False):
        possible = np.flatnonzero(day['hour'].to_numpy() >= first)
        if not len(possible) or possible[0] + WINDOW > len(day):
            raise ValueError('Постоянный блок не помещается в полные сутки')
        begin = possible[0]
        chosen.loc[day.index[begin:begin + WINDOW]] = True
    return chosen


def _mean_cost(d, chosen):
    return d['price'].where(chosen).groupby(d['date']).sum(min_count=WINDOW).mean()


def best_block(train):
    costs = {f: _mean_cost(train, static_hours(train, f)) for f in range(24 - WINDOW + 1)}
    return min(costs, key=costs.get)


def block_hours(d, column):
    """Непрерывный блок физических часов в пределах местных суток."""
    chosen = pd.Series(False, index=d.index)
    for _, day in d.groupby('date', sort=False):
        if day[column].isna().any() or len(day) < WINDOW:
            raise ValueError('Для выбора блока нужны полные конечные прогнозы')
        if not day.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all():
            raise ValueError('Часовая сетка должна быть непрерывной')
        end = day.index.get_loc(day[column].rolling(WINDOW).sum().idxmin())
        chosen.loc[day.index[end-WINDOW+1:end+1]] = True
    return chosen


def block_cost(d, column):
    return _mean_cost(d, block_hours(d, column))


def evaluate(train, test, pred):
    d = test.assign(pred=pred)
    if d.empty or not np.isfinite(d['pred']).all():
        raise ValueError('Проверочный набор пуст или прогноз не конечен')
    picked = d.groupby('date')['pred'].rank(method='first') <= WINDOW
    key = (str(train.index[0]), str(train.index[-1]), len(train), str(d.index[0]), str(d.index[-1]),
           len(d), float(train.price.sum()), float(d.price.sum()))
    if key not in _STATIC_CACHE:
        first = best_block(train)
        costs = [_mean_cost(d, static_hours(d, f)) for f in range(24-WINDOW+1)]
        _STATIC_CACHE[key] = first, costs[first], min(costs)
    first, static, hindsight = _STATIC_CACHE[key]
    forecast_hours, ideal_hours = block_hours(d, 'pred'), block_hours(d, 'price')
    forecast, ideal = _mean_cost(d, forecast_hours), _mean_cost(d, ideal_hours)
    overlap = (forecast_hours & ideal_hours).groupby(d['date']).sum()
    ratio = lambda cost, base: 100*(1-cost/base) if base > 0 else np.nan
    return {
      'MAE': (d['price']-d['pred']).abs().mean(),
      'угадано окон, %': 100*(picked & d['is_cheap']).groupby(d['date']).sum().mean()/WINDOW,
      'совпадение часов блока, %': 100*overlap.mean()/WINDOW,
      'точный блок, %': 100*overlap.eq(WINDOW).mean(),
      'сожаление блока': forecast-ideal,
      'суток проверки': d['date'].nunique(),
      'постоянный график': f'{first:02d}:00 + {WINDOW} ч',
      'стоимость: постоянный график': static,
      'стоимость: по прогнозу': forecast,
      'стоимость: идеальный выбор': ideal,
      'экономия к постоянному графику, %': ratio(forecast, static),
      'максимум экономии, %': ratio(ideal, static),
      'экономия к лучшему графику задним числом, %': ratio(forecast, hindsight),
    }


ZONES = ['DE-LU','ES','PT','FR','NL','BE','AT','CH','PL','CZ','SK','HU','RO','BG','SI','HR','GR','IT-North',
         'DK1','DK2','SE3','SE4','NO2','FI','EE','LT']
ZONE_COUNTRY = {'DE-LU':'DE','GR':'EL','IT-North':'IT','DK1':'DK','DK2':'DK','SE3':'SE','SE4':'SE','NO2':'NO'}


def zones_overview(start, end):
    from src.etl import get
    rows = []
    for zone in ZONES:
        print('Обзор зоны:', zone, flush=True)
        raw = get('https://api.energy-charts.info/price', {'bzn':zone, 'start':start, 'end':end}).json()
        price = pd.Series(raw['price'],index=pd.to_datetime(raw['unix_seconds'],unit='s',utc=True)).resample('h').mean()
        df = price.to_frame('price')
        local = df.index.tz_convert('Europe/Berlin')
        df['hour'], df['date'] = local.hour, local.strftime('%Y-%m-%d')
        df = complete_days(df.dropna(), 'Europe/Berlin')
        df['is_cheap'] = df.groupby('date')['price'].rank(method='first') <= WINDOW
        df = add_lags(df)
        train, test = df[df['date'] < SPLIT], df[df['date'] >= SPLIT]
        r = evaluate(train,test,test['baseline'])
        rows.append({'зона':zone,'постоянный график':r['постоянный график'],'средняя цена':test.price.mean(),
                     'потолок экономии, %':r['максимум экономии, %'],
                     'экономия базового правила, %':r['экономия к постоянному графику, %']})
    return pd.DataFrame(rows).set_index('зона').sort_values('потолок экономии, %',ascending=False)


def zones_with_mix(overview,start='2023-01-01',end='2025-12-31'):
    from src.etl import load_generation_mix
    table = overview.copy()
    table['страна'] = [ZONE_COUNTRY.get(z,z) for z in table.index]
    mix = load_generation_mix(sorted(set(table['страна'])-{'CH'}),start,end)
    table = table.join(mix.rename(columns={'wind':'доля ветра','solar':'доля солнца','hydro':'доля ГЭС',
                                          'fossil':'доля ископаемого','nuclear':'доля АЭС'}),on='страна')
    table['ветер − солнце'] = table['доля ветра']-table['доля солнца']
    return table.dropna(subset=['доля ветра'])


BASELINE_WINDOWS = {'неделя (7 дн.)':7,'квартал (91 дн.)':91,'год (365 дн.)':365,'вся история':None}


def baseline_windows(market):
    df = load_market(market,full_history=True)
    daily = df.pivot_table(index='date',columns='hour',values='price').reindex(columns=range(24))
    daily.index = pd.to_datetime(daily.index)
    daily = daily.reindex(pd.date_range(daily.index.min(),daily.index.max(),freq='D')).interpolate(axis=1,limit_area='inside')
    rows = []
    for name,days in BASELINE_WINDOWS.items():
        avg = (daily.rolling(days,min_periods=days) if days else daily.expanding(min_periods=7)).mean().shift(1)
        avg.index = avg.index.strftime('%Y-%m-%d')
        keys = pd.MultiIndex.from_arrays([df['date'],df['hour']])
        d = df.assign(rule=avg.stack().reindex(keys).to_numpy())
        good = d['rule'].notna().groupby(d['date']).all()
        _train,test = split(d[d['date'].isin(good[good].index)],market)
        # Единый эталон для всех вариантов памяти, без сокращения обучения для 365 дней.
        fixed_train,_ = split(df,market)
        rows.append({'правило':name,**evaluate(fixed_train,test,test['rule'])})
    return pd.DataFrame(rows).set_index('правило').infer_objects()
