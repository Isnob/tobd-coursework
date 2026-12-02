import unittest

import numpy as np
import pandas as pd
from src.advance import (
    candidates,
    case_cost,
    choose_block,
    known_prices,
    make_panel,
)


class AdvanceTests(unittest.TestCase):
    def data(self):
        ix=pd.date_range('2024-01-01','2024-05-01',inclusive='left',freq='h',tz='UTC')
        d=pd.DataFrame({'price':np.arange(len(ix),dtype=float),'date':ix.strftime('%Y-%m-%d'),
                        'hour':ix.hour,'dow':ix.day_of_week,'month':ix.month},index=ix)
        w=pd.DataFrame(index=ix)
        for h in [1,2]:
            for v in ['temperature_2m','wind_speed_100m','shortwave_radiation','cloud_cover']:w[f'{v}_previous_day{h+2}']=1.
        return d,w

    def test_future_realised_prices_do_not_enter_features(self):
        d,w=self.data();a=make_panel(d,w,[1,2]);changed=d.copy();changed.loc[changed.date>'2024-03-01','price']=-99999
        b=make_panel(changed,w,[1,2]);cols=['origin_hour_price','origin_day_mean','recent_profile','weekly_price','weekday4']
        for h in [1,2]:
            x=a[(a.origin=='2024-03-01')&(a.horizon==h)];y=b[(b.origin=='2024-03-01')&(b.horizon==h)]
            pd.testing.assert_frame_equal(x[cols],y[cols]);self.assertEqual(len(x),24)

    def test_auction_delivery_day_prevents_portugal_leak(self):
        d,w=self.data();local=d.index.tz_convert('Europe/Lisbon');d['date']=local.strftime('%Y-%m-%d');d['hour']=local.hour
        a=make_panel(d,w,[1,2],'Europe/Berlin')
        changed=d.copy();changed.loc[changed.index>=pd.Timestamp('2024-02-15T23:00Z'),'price']=-99999
        b=make_panel(changed,w,[1,2],'Europe/Berlin')
        cols=['origin_hour_price','origin_day_mean','recent_profile','weekly_price','weekday4']
        x=a[a.origin=='2024-02-15'];y=b[b.origin=='2024-02-15']
        pd.testing.assert_frame_equal(x[cols],y[cols])
        self.assertEqual(len(x[x.horizon==0]),1)
        self.assertFalse(known_prices(pd.DatetimeIndex(['2024-02-15T23:00Z']),'2024-02-15','PT')[0])
        self.assertTrue(known_prices(pd.DatetimeIndex(['2024-02-15T22:00Z']),'2024-02-15','FI')[0])

    def test_choice_can_cross_midnight_and_select_later_day(self):
        prices=np.full(48,100.);prices[21:27]=1.
        self.assertEqual(choose_block(prices),21)
        self.assertEqual(case_cost(prices,21),6.)
        self.assertEqual(choose_block(np.ones(48)),0)

    def test_task_deadline_and_prep_are_separate(self):
        d,_=self.data();c=candidates(d,'2024-03-01','UTC',48,duration=6,min_lead_hours=12)
        self.assertEqual(len(c),36);self.assertEqual(c.index[0],pd.Timestamp('2024-03-01T21:00Z'))
        self.assertEqual(c.index[-1]+pd.Timedelta(hours=1),pd.Timestamp('2024-03-03T09:00Z'))
        self.assertIsNone(candidates(d,'2024-03-01','UTC',12,duration=6,min_lead_hours=8))

    def test_dst_decision_is_nine_local_and_duration_physical(self):
        d,_=self.data();c=candidates(d,'2024-03-31','Europe/Berlin',24)
        self.assertEqual(c.index[0].tz_convert('Europe/Berlin').hour,9)
        self.assertEqual(len(c),24)
        self.assertTrue(c.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all())

    def test_incomplete_actual_window_is_excluded(self):
        d,_=self.data();d.loc[pd.Timestamp('2024-03-02T05:00Z'),'price']=np.nan
        self.assertIsNone(candidates(d,'2024-03-01','UTC',24))

if __name__=='__main__':unittest.main()
