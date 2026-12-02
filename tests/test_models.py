"""Проверки свойств, влияющих на достоверность эксперимента."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import models


def fixture(start,end,tz='Europe/Berlin'):
    idx=pd.date_range(start,end,freq='h',inclusive='left',tz=tz).tz_convert('UTC')
    loc=idx.tz_convert(tz)
    d=pd.DataFrame({'price':np.arange(len(idx),dtype=float)+1,'hour':loc.hour,'date':loc.strftime('%Y-%m-%d')},index=idx)
    d['news_count']=pd.factorize(d.date)[0]+1
    d['news_signal']=d.news_count/100
    d['is_cheap']=d.groupby('date').price.rank(method='first')<=6
    return d


class CalendarTests(unittest.TestCase):
    def test_dst_physical_duration_and_ranking(self):
        for start,end in [('2026-03-28','2026-03-31'),('2025-10-25','2025-10-28')]:
            d=fixture(start,end)
            self.assertEqual(len(models.complete_days(d,'Europe/Berlin')),len(d))
            for chosen in [models.static_hours(d,0),models.static_hours(d,2),models.static_hours(d,18),models.block_hours(d,'price')]:
                self.assertTrue(chosen.groupby(d.date).sum().eq(6).all())
                for _,g in d[chosen].groupby('date'):
                    self.assertTrue(g.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all())
            self.assertTrue(d.groupby('date').is_cheap.sum().eq(6).all())

    def test_lags_match_calendar_clock_after_dst(self):
        for start,end,target in [('2026-03-01','2026-04-02','2026-03-29'),('2025-10-01','2025-11-02','2025-10-26')]:
            d=fixture(start,end)
            lag=models.add_lags(d)
            day=lag[(lag.date==target)&(lag.hour==12)]
            before=(pd.Timestamp(target)-pd.Timedelta(days=1)).strftime('%Y-%m-%d')
            expected=d[(d.date==before)&(d.hour==12)].price.iloc[0]
            self.assertEqual(day.lag_day.iloc[0],expected)

    def test_future_prices_do_not_change_features(self):
        d=fixture('2026-01-01','2026-02-01')
        for horizon in [1,7]:
            old=models.add_lags(d,horizon)
            changed=d.copy()
            changed.loc[changed.date>='2026-01-20','price']+=1e6
            new=models.add_lags(changed,horizon)
            pd.testing.assert_frame_equal(old[old.date=='2026-01-20'][models.LAGS],new[new.date=='2026-01-20'][models.LAGS])
            target=old[old.date=='2026-01-20']
            news_date=(pd.Timestamp('2026-01-20')-pd.Timedelta(days=horizon+1)).strftime('%Y-%m-%d')
            self.assertEqual(target.news_count_lag.iloc[0],d[d.date==news_date].news_count.iloc[0])

    def test_local_split_does_not_cut_first_day(self):
        self.assertEqual(models.MARKETS['Россия: Сибирь'][1], 'Asia/Krasnoyarsk')
        d=fixture('2025-09-29','2025-10-03','Asia/Krasnoyarsk')
        train,test=models.split(d,'Россия: Сибирь')
        self.assertEqual(test[test.date=='2025-10-01'].shape[0],24)
        self.assertEqual(train.date.max(),'2025-09-30')

    def test_incomplete_days_are_excluded(self):
        d=fixture('2026-01-01','2026-01-04').iloc[1:]
        got=models.complete_days(d,'Europe/Berlin')
        self.assertEqual(got.date.nunique(),2)

    def test_ties_and_perfect_forecast(self):
        d=fixture('2026-01-01','2026-01-05')
        d['price']=10.0
        d['is_cheap']=d.groupby('date').price.rank(method='first')<=6
        got=models.evaluate(d,d,d.price)
        self.assertEqual(got['угадано окон, %'],100)
        self.assertEqual(got['совпадение часов блока, %'],100)
        self.assertAlmostEqual(got['стоимость: по прогнозу'],60)
        self.assertEqual(got['сожаление блока'],0)

if __name__=='__main__':unittest.main()
