import unittest
import numpy as np
import pandas as pd
from daily_engine import Market,simulate

def fixture(two_periods=False):
    dates=pd.bdate_range('2024-01-01',periods=8)
    prices=pd.DataFrame([{'date':d,'symbol':s,'open':100.,'close':100.,'high':101.,'low':99.,'volume':100.,'amount':10000.} for d in dates for s in ['a','b']])
    rows=[{'signal_date':dates[0],'entry_date':dates[1],'exit_date':dates[3] if two_periods else dates[-1],'symbol':'a','weight':1.}]
    if two_periods:rows.append({'signal_date':dates[4],'entry_date':dates[5],'exit_date':dates[-1],'symbol':'a','weight':1.})
    return dates,prices,pd.DataFrame(rows)

class DailyTests(unittest.TestCase):
    def test_entry_earns_open_to_close_only(self):
        dates,p,t=fixture();p.loc[p.date.ge(dates[1]),['open','close','high','low']]*=2
        d,_,_=simulate(Market(p),t,'delta',0)
        self.assertAlmostEqual(d.nav.iloc[-1],1.)
    def test_entry_intraday_is_earned(self):
        dates,p,t=fixture();p.loc[p.date.ge(dates[1]),['close','high']]*=1.1;p.loc[p.date.gt(dates[1]),['open','low']]*=1.1
        d,_,_=simulate(Market(p),t,'delta',0);self.assertAlmostEqual(d.nav.iloc[-1],1.1)
    def test_funded_costs_and_terminal_sale(self):
        _,p,t=fixture();d,tr,_=simulate(Market(p),t,'delta',25)
        self.assertGreaterEqual(d.cash.min(),-1e-12);self.assertAlmostEqual(d.nav.iloc[-1],.9975/1.0025)
        self.assertEqual(len(tr),2);self.assertEqual(d.held_stocks.iloc[-1],0)
    def test_original_fee_credit_reproduces_formula(self):
        _,p,t=fixture();d,_,_=simulate(Market(p),t,'legacy_credit',25)
        self.assertAlmostEqual(d.nav.iloc[-1],.995);self.assertLess(d.cash.min(),0)
    def test_explicit_exit_and_cash_gap(self):
        dates,p,t=fixture(True);p.loc[p.date.ge(dates[4]),['open','close','high','low']]*=1.5
        q,_,_=simulate(Market(p),t,'quarter_exit',0);cont,_,_=simulate(Market(p),t,'delta',0)
        self.assertAlmostEqual(q.nav.iloc[-1],1.);self.assertAlmostEqual(cont.nav.iloc[-1],1.5)
        self.assertEqual(q.loc[q.date.eq(dates[4]),'held_stocks'].iloc[0],0)
    def test_delta_avoids_retrading_unchanged_positions(self):
        _,p,t=fixture(True);a,ta,_=simulate(Market(p),t,'full_rebuild',25);b,tb,_=simulate(Market(p),t,'delta',25)
        self.assertEqual(len(ta),4);self.assertEqual(len(tb),2);self.assertGreater(b.nav.iloc[-1],a.nav.iloc[-1])
    def test_zero_cost_same_timing_same_results(self):
        dates,p,t=fixture(True);p.loc[p.date.ge(dates[2]),['open','close','high','low']]*=1.2
        a,_,_=simulate(Market(p),t,'full_rebuild',0);b,_,_=simulate(Market(p),t,'delta',0)
        np.testing.assert_allclose(a.nav,b.nav,atol=1e-12)
    def test_blocked_buy_stays_cash(self):
        dates,p,t=fixture();p.loc[p.date.eq(dates[1])&p.symbol.eq('a'),'volume']=0
        d,tr,_=simulate(Market(p),t,'delta',25);self.assertTrue(tr.empty);self.assertAlmostEqual(d.cash.iloc[-1],1.)
    def test_failed_quarter_exit_is_not_fake_sale(self):
        dates,p,t=fixture(True);p.loc[p.date.eq(dates[3])&p.symbol.eq('a'),'volume']=0
        d,tr,_=simulate(Market(p),t,'quarter_exit',25)
        self.assertEqual(d.loc[d.date.eq(dates[3]),'held_stocks'].iloc[0],1)
        self.assertTrue(((tr.date==dates[4])&(tr.phase=='retry_open')).any())
    def test_future_prices_do_not_change_past_nav(self):
        dates,p,t=fixture(True);a,_,_=simulate(Market(p),t,'delta',25)
        p.loc[p.date.ge(dates[5]),['open','close','high','low']]*=5;b,_,_=simulate(Market(p),t,'delta',25)
        np.testing.assert_array_equal(a.nav.iloc[:5],b.nav.iloc[:5])
    def test_holdings_and_cash_reconstruct_equity(self):
        _,p,t=fixture();d,tr,h=simulate(Market(p),t,'delta',25,True)
        values=h.groupby('date').market_value.sum().reindex(d.date,fill_value=0).to_numpy()
        np.testing.assert_allclose(d.cash+values,d.nav,atol=1e-12)
        np.testing.assert_allclose(tr.notional*.0025,tr.fee)

if __name__=='__main__':unittest.main(verbosity=2)
