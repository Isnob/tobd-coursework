"""Измерения времени этапов загрузки, подготовки, слияния, хранения и анализа."""
import json
import platform
import sqlite3
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import advance
import analysis
import etl
import models

START, END = '2019-01-01', '2026-11-04'


def measure(rows, stage, name, func, repeats=3):
    """Замеряет медиану времени выполнения func за repeats прогонов."""
    elapsed = []
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = func()
        elapsed.append(time.perf_counter() - t0)
    rows.append({
        'стадия': stage,
        'операция': name,
        'секунд': float(np.median(elapsed)),
        'повторов': repeats,
    })
    return result


def benchmark_bollinger(de_market):
    """Расчёт полос Боллинджера для окон 7, 14, 20 и 30 суток."""
    daily = de_market.groupby('date')['price'].mean()
    out = {}
    for w in (7, 14, 20, 30):
        mean = daily.rolling(w).mean().shift(1)
        sd = daily.rolling(w).std().shift(1)
        out[w] = pd.DataFrame({
            'price': daily,
            'lower': mean - 2 * sd,
            'upper': mean + 2 * sd,
        }).dropna()
    return out


def benchmark_kmeans(de_market):
    """Подбор k=2..6 по силуэту и устойчивости ARI на суточных профилях цены."""
    train, _ = models.split(de_market, 'Германия')
    shape = analysis.cluster_shapes(train)
    best_k, best_score = 2, -1.0
    for k in range(2, 7):
        fits = [KMeans(n_clusters=k, n_init=10, random_state=s).fit(shape) for s in (0, 1, 2)]
        score = silhouette_score(shape, fits[0].labels_, sample_size=min(1000, len(shape)), random_state=0)
        _ = np.mean([adjusted_rand_score(a.labels_, b.labels_) for a, b in combinations(fits, 2)])
        if score > best_score:
            best_k, best_score = k, score
    return best_k, best_score


def benchmark_single_day_models(de_market):
    """Обучение и прогноз трёх ML-моделей на однодневном контуре Германии."""
    df = models.add_lags(de_market)
    train, test = models.split(df, 'Германия')
    cols = models.CALENDAR + models.LAGS + models.WEATHER
    preds = {}
    for name, model in models.make_models().items():
        model.fit(train[cols], train['price'])
        preds[name] = model.predict(test[cols])
    return preds


def benchmark_advance_de(panel):
    """Обучение и прогноз шести многодневных ML-моделей для зоны DE-LU."""
    matched = panel.dropna(subset=advance.WEATHER)
    train = matched[matched['date'] < '2026-01-01']
    future = matched[matched['origin'] >= '2026-01-01']
    preds = {}
    for use_weather in (False, True):
        cols = advance.BASE + (advance.WEATHER if use_weather else [])
        for key, model in advance.make_models().items():
            model.fit(train[cols], train['price'])
            preds[(key, use_weather)] = model.predict(future[cols])
    return preds


def build_advance_summary():
    """Сводит время обучения по 28 зонам с ошибкой MAE и экономией при W=72, L=24."""
    adv_dir = Path('results/advance')
    timings = pd.read_csv(adv_dir / 'timings.csv')
    test_t = timings[timings['period'] == 'test']
    t_sum = test_t.groupby('method').agg(
        зон=('zone', 'nunique'),
        строк_обучения=('rows', 'mean'),
        среднее_на_зону_с=('fit_seconds', 'mean'),
        сумма_28_зон_с=('fit_seconds', 'sum'),
    )
    fm = pd.read_csv(adv_dir / 'forecast_metrics.csv')
    fm_de = fm[(fm['period'] == 'test') & (fm['zone'] == 'DE-LU')]
    mae_3d = fm_de[fm_de['horizon_days'] == 3].set_index('method')['MAE'].rename('MAE_DE_3сут')
    mae_mean = fm.groupby('method')['MAE'].mean().rename('MAE_средняя_28зон')

    pm = pd.read_csv(adv_dir / 'planning_metrics.csv')
    pm_72 = pm[(pm['window_hours'] == 72) & (pm['min_lead_hours'] == 24)]
    eu_zones = [z for z in models.ZONES]
    sav_eu = pm_72[pm_72['zone'].isin(eu_zones)].groupby('method')['saving_vs_annual_pct'].mean().rename('экономия_26ЕС_W72_L24_%')
    sav_de = pm_72[pm_72['zone'] == 'DE-LU'].set_index('method')['saving_vs_annual_pct'].rename('экономия_DE_W72_L24_%')

    summary = t_sum.join(mae_3d).join(mae_mean).join(sav_de).join(sav_eu)
    summary.to_csv('results/advance_timings_summary.csv')
    return float(test_t['fit_seconds'].sum())


def run():
    """Выполняет все замеры стадий и сохраняет результаты в results/."""
    rows = []
    print('Загрузка из зафиксированного HTTP-кэша и файлов', flush=True)
    price = measure(rows, 'загрузка', 'Energy-Charts: цена, HTTP-кэш', lambda: etl.load_price(START, END))
    power = measure(rows, 'загрузка', 'Energy-Charts: генерация, HTTP-кэш', lambda: etl.load_power(START, END))
    weather = measure(rows, 'загрузка', 'Open-Meteo Archive: JSON-кэш, Германия', lambda: etl.load_weather(START, END))
    adv_weather, adv_horizons = measure(
        rows, 'загрузка', 'Open-Meteo Previous Runs: Parquet, DE-LU',
        lambda: advance.load_weather('DE-LU'),
    )
    adv_prices = measure(
        rows, 'загрузка', 'Energy-Charts (advance): JSON-архив, DE-LU',
        lambda: advance.load_prices('DE-LU'),
    )
    holidays = measure(rows, 'загрузка', 'праздники: HTTP-кэш', lambda: etl.load_holidays(START, END))
    eurostat = measure(rows, 'загрузка', 'Eurostat: XML из HTTP-кэша', lambda: etl.load_eurostat(START, END))
    opsd = measure(rows, 'загрузка', 'OPSD: SQLite', etl.load_opsd)
    news_raw = measure(rows, 'загрузка', 'новости: сохранённые RSS', lambda: etl.load_news(START, END))
    ru = measure(rows, 'загрузка', 'АТС: сохранённые XLS', lambda: etl.load_russia(START, END))

    wr = etl.load_weather(etl.RU_START, END, etl.CITIES_RU)
    hr = etl.load_holidays(etl.RU_START, END, 'RU')

    ph = measure(rows, 'подготовка', 'цены: приведение к часу', lambda: etl.clean_price(price))
    pwh = measure(rows, 'подготовка', 'генерация: приведение к часу', lambda: etl.clean_power(power))
    wh = measure(rows, 'подготовка', 'погода: сведение городов и мода WMO', lambda: etl.clean_weather(weather))
    news = measure(rows, 'подготовка', 'очистка и разметка текстов', lambda: etl.annotate_news(news_raw))
    news = news[news['date'].between(START, END)]
    vec = measure(rows, 'подготовка', 'TF-IDF', lambda: TfidfVectorizer(min_df=5).fit_transform(news['title']))
    adv_panel = measure(
        rows, 'подготовка', 'многодневная панель признаков (DE-LU, 1–5 сут.)',
        lambda: advance.make_panel(adv_prices, adv_weather, adv_horizons, 'Europe/Berlin'),
    )

    dataset = measure(
        rows, 'слияние', 'Германия: объединение источников',
        lambda: etl.build_dataset(ph, pwh, wh, holidays, eurostat, news),
    )
    measure(rows, 'слияние', 'Россия: агрегирование 20 ЗСП и объединение', lambda: etl.build_russia(ru, wr, hr))
    measure(rows, 'слияние', 'Литва: загрузка и объединение', lambda: etl.build_zone('LT', etl.EXTRA_START, END))

    Path('data/compare').mkdir(exist_ok=True)
    storage = []
    formats = [
        ('CSV', 'data/compare/hourly.csv',
         lambda: dataset.to_csv('data/compare/hourly.csv', index=False),
         lambda: pd.read_csv('data/compare/hourly.csv')),
        ('Parquet', 'data/compare/hourly.parquet',
         lambda: dataset.to_parquet('data/compare/hourly.parquet', index=False),
         lambda: pd.read_parquet('data/compare/hourly.parquet')),
        ('SQLite', 'data/compare/hourly.db',
         lambda: dataset.to_sql('hourly', sqlite3.connect('data/compare/hourly.db'), if_exists='replace', index=False),
         lambda: pd.read_sql('SELECT * FROM hourly', sqlite3.connect('data/compare/hourly.db'))),
    ]
    for name, path, write_fn, read_fn in formats:
        measure(rows, 'хранение', f'{name}: запись', write_fn)
        measure(rows, 'хранение', f'{name}: чтение', read_fn)
        storage.append({
            'формат': name,
            'запись, с': rows[-2]['секунд'],
            'чтение, с': rows[-1]['секунд'],
            'размер, МБ': Path(path).stat().st_size / 2**20,
        })

    print('Замер алгоритмов анализа данных', flush=True)
    de_market = models.load_market('Германия', full_history=True)
    corr_cols = ['load', 'residual_load', 'res_share', 'solar', 'wind_onshore', 'gas']
    measure(rows, 'анализ', 'ранговые корреляции Спирмена (DE-LU)',
            lambda: de_market[corr_cols].corrwith(de_market['price'], method='spearman'))
    measure(rows, 'анализ', 'полосы Боллинджера (окна 7, 14, 20, 30 сут.)',
            lambda: benchmark_bollinger(de_market))
    measure(rows, 'анализ', 'кластеризация K-Means (k=2..6, силуэт и ARI)',
            lambda: benchmark_kmeans(de_market))
    measure(rows, 'анализ', 'базовые правила: 4 окна памяти (DE-LU)',
            lambda: models.baseline_windows('Германия'))
    measure(rows, 'анализ', 'ML 1-сут. прогноз (ARX, лес, бустинг — DE-LU)',
            lambda: benchmark_single_day_models(de_market), repeats=1)
    measure(rows, 'анализ', 'ML многодневный прогноз (6 вариантов — DE-LU)',
            lambda: benchmark_advance_de(adv_panel), repeats=1)

    adv_total_s = build_advance_summary()
    pd.DataFrame(rows).to_csv('results/stage_times.csv', index=False)
    pd.DataFrame(storage).to_csv('results/storage.csv', index=False)

    counts = {
        name: {'rows': len(d), 'nulls': int(d.isna().sum().sum())}
        for name, d in [
            ('price', price), ('power', power), ('weather', weather),
            ('holidays', holidays), ('eurostat', eurostat), ('opsd', opsd),
            ('news_raw', news_raw), ('news', news), ('ru_raw', ru),
        ]
    }
    meta = {
        'snapshot_end': END,
        'platform': platform.platform(),
        'python': sys.version.split()[0],
        'timing_mode': 'local files, Parquet archives and cached HTTP responses, 3 repeats median (1 pass for ML); network time excluded',
        'source_counts': counts,
        'tfidf_shape': list(vec.shape),
        'eurostat_last_month': str(eurostat.index.max()),
        'advance_panel_shape_de': list(adv_panel.shape),
        'advance_28_zones_test_fit_total_s': adv_total_s,
    }
    Path('results/preparation.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print('Замеры сохранены', flush=True)


if __name__ == '__main__':
    run()
