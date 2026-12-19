"""Explicit long-only shares/cash accounting; original reconstruction is diagnostic only."""
import numpy as np
import pandas as pd

POLICIES=['legacy_credit','funded_price_only','quarter_exit','full_rebuild','delta']

class Market:
    def __init__(self,prices):
        assert not prices.duplicated(['date','symbol']).any()
        self.codes=sorted(prices.symbol.unique());self.lookup={s:i for i,s in enumerate(self.codes)}
        self.dates=pd.DatetimeIndex(sorted(prices.date.unique()))
        self.data={c:prices.pivot(index='date',columns='symbol',values=c).reindex(index=self.dates,columns=self.codes).to_numpy(float) for c in ['open','close','volume','amount','high','low']}
        self.close_marks=pd.DataFrame(self.data['close']).where(lambda x:x>0).ffill().to_numpy()

def simulate(market,targets,policy='delta',cost_bps=25,keep_holdings=False,*,open_proxy='daily_bar'):
    if open_proxy not in ('daily_bar','unpaused') or (open_proxy=='unpaused' and policy!='delta'):
        raise ValueError('Invalid opening eligibility rule')
    if policy not in POLICIES or cost_bps<0:raise ValueError('Invalid policy/cost')
    fee=cost_bps/10000.;legacy=policy=='legacy_credit';strict=policy not in ['legacy_credit','funded_price_only']
    quarter_exit=policy in ['legacy_credit','funded_price_only','quarter_exit']
    events={};exits=set(pd.to_datetime(targets.exit_date.unique()))
    for entry,g in targets.groupby('entry_date'):
        if g.symbol.duplicated().any() or (g.weight<0).any() or g.weight.sum()>1+1e-9:raise ValueError('Invalid target weights')
        w=np.zeros(len(market.codes))
        for row in g.itertuples():w[market.lookup[row.symbol]]=row.weight
        events[pd.Timestamp(entry)]=(pd.Timestamp(g.signal_date.iloc[0]),w)
        assert g.signal_date.iloc[0]<entry
    first=targets.signal_date.min();last=targets.exit_date.max()
    indices=np.flatnonzero((market.dates>=first)&(market.dates<=last))
    shares=np.zeros(len(market.codes));cash=1.;previous=1.;daily=[];trades=[];holdings=[]
    pending_exit=False;last_signal=first;total_blocked=0
    for i in indices:
        date=market.dates[i];op=market.data['open'][i];cl=market.data['close'][i]
        prior=market.close_marks[i-1] if i else np.full(len(shares),np.nan)
        open_marks=np.where(np.isfinite(op)&(op>0),op,prior)
        close_marks=np.where(np.isfinite(cl)&(cl>0),cl,prior)
        close_marks=np.where(np.isfinite(close_marks),close_marks,open_marks)
        if np.any((shares>1e-12)&~np.isfinite(open_marks)):raise ValueError('Held asset lacks open valuation')
        open_marks=np.nan_to_num(open_marks);close_marks=np.nan_to_num(close_marks)
        overnight=float(shares@(open_marks-np.nan_to_num(prior)))
        # Historical delisting with no verifiable cash recovery. No fictitious sell.
        for code in getattr(market,'writeoffs',{}).get(date,[]):
            j=market.lookup[code]
            overnight-=shares[j]*open_marks[j]
            shares[j]=0.

        start_cash=cash;start_shares=shares.copy();day_cost=0.;notional=0.;blocked=0
        bar=(market.data['volume'][i]>0)&(market.data['amount'][i]>0)&np.isfinite(market.data['high'][i])&np.isfinite(market.data['low'][i])&~np.isclose(market.data['high'][i],market.data['low'][i],rtol=1e-8,atol=1e-10)
        can_open=np.isfinite(op)&(op>0);can_close=np.isfinite(cl)&(cl>0)
        if strict:
            can_open &= bar if open_proxy=='daily_bar' else (market.data['paused'][i]==0)
            can_close &= bar
        else:can_close=close_marks>0  # Original last-valid-close exit assumption.

        def trade(quantities,prices,phase):
            nonlocal cash,shares,day_cost,notional
            for j in np.flatnonzero(np.abs(quantities)>1e-14):
                q=float(quantities[j]);amount=abs(q)*prices[j];charge=amount*fee
                cash-=q*prices[j]+charge;shares[j]+=q;day_cost+=charge;notional+=amount
                trades.append({'date':date,'signal_date':last_signal,'phase':phase,'symbol':market.codes[j],
                  'side':'buy' if q>0 else 'sell','quantity_change':q,'price':prices[j],'notional':amount,'fee':charge})

        def liquidate(can,marks,phase):
            nonlocal blocked
            blocked+=int(((shares>1e-12)&~can).sum())
            trade(np.where(can,-shares,0.),marks,phase)

        if pending_exit and date not in events:
            liquidate(can_open,open_marks,'retry_open');pending_exit=bool((shares>1e-12).any())
        if date in events:
            last_signal,w=events[date]
            before=float(cash+shares@open_marks)
            if policy!='delta':liquidate(can_open,open_marks,'rebalance_open')
            current=shares*open_marks
            target=before*w
            if policy=='delta':
                sell=np.where(can_open,np.maximum(current-target,0),0)
                trade(-np.divide(sell,open_marks,out=np.zeros_like(sell),where=can_open),open_marks,'rebalance_open')
            current=shares*open_marks
            desired=np.maximum(target-current,0)
            blocked+=int(((np.abs(target-current)>1e-12)&~can_open).sum())
            buy=np.where(can_open,desired,0)
            if not legacy and buy.sum()>0:buy*=min(1.,max(0.,cash)/(buy.sum()*(1+fee)))
            trade(np.divide(buy,open_marks,out=np.zeros_like(buy),where=can_open),open_marks,'rebalance_open')
            pending_exit=False
        after_open_shares=shares.copy()
        intraday=float(after_open_shares@(close_marks-open_marks))
        if (quarter_exit and date in exits) or date==last:
            liquidate(can_close,close_marks,'quarter_close' if quarter_exit else 'terminal_close')
            pending_exit=bool((shares>1e-12).any())
        if not legacy and cash<-1e-9:raise ValueError('Unfunded purchases')
        if shares.min()<-1e-9:raise ValueError('Short position')
        shares[np.abs(shares)<1e-14]=0
        if np.any((shares>0)&(close_marks<=0)):raise ValueError('Missing held valuation')
        values=shares*close_marks;nav=float(cash+values.sum())
        if nav<=0:raise ValueError('Nonpositive NAV')
        # P&L includes only actual held overnight/intraday exposure and actual charged costs.
        np.testing.assert_allclose(nav-previous,overnight+intraday-day_cost,atol=1e-9)
        daily.append({'date':date,'nav':nav,'return':nav/previous-1,'cash':cash,'cash_weight':cash/nav,
          'positions_value':float(values.sum()),'fee':day_cost,'fee_fraction':day_cost/previous,'traded_notional':notional,
          'traded_fraction':notional/previous,'overnight_pnl':overnight,'intraday_pnl':intraday,
          'held_stocks':int((shares>1e-12).sum()),'blocked_orders':blocked,
          'stale_held_quotes':int(((shares>1e-12)&((market.data['volume'][i]<=0)|~np.isfinite(cl))).sum()),
          'quarter_end':date in exits,'rebalance':date in events})
        if keep_holdings:
            ix=np.flatnonzero(shares>1e-12)
            if len(ix):holdings.append(pd.DataFrame({'date':date,'symbol':np.asarray(market.codes)[ix],'shares':shares[ix],
              'mark_close':close_marks[ix],'market_value':values[ix],'weight':values[ix]/nav}))
        previous=nav;total_blocked+=blocked
    return pd.DataFrame(daily),pd.DataFrame(trades),pd.concat(holdings,ignore_index=True) if holdings else pd.DataFrame(columns=['date','symbol','shares','mark_close','market_value','weight'])

def metrics(d,n_quarters=None):
    r=d['return'].to_numpy();nav=np.cumprod(1+r);n=len(r);sd=r.std(ddof=1)
    if n_quarters is None:n_quarters=d.date.dt.to_period('Q').nunique()
    qnav=d.groupby(d.date.dt.to_period('Q')).nav.last().to_numpy();qnav=qnav/(d.nav.iloc[0]/(1+d['return'].iloc[0]))
    qret=qnav/np.r_[1.,qnav[:-1]]-1
    return {'days':n,'quarters':n_quarters,'total_return':nav[-1]-1,'annual_return_quarter_span':nav[-1]**(4/n_quarters)-1,
      'annual_return_252':nav[-1]**(252/n)-1,'daily_sharpe':float(r.mean()/sd*np.sqrt(252)) if sd>0 else np.nan,
      'annual_volatility':float(sd*np.sqrt(252)),'daily_max_drawdown':float((nav/np.maximum.accumulate(np.r_[1.,nav])[1:]-1).min()),
      'quarterly_max_drawdown':float((qnav/np.maximum.accumulate(np.r_[1.,qnav])[1:]-1).min()),
      'quarterly_sharpe':float(qret.mean()/qret.std(ddof=1)*2) if len(qret)>1 and qret.std(ddof=1)>0 else np.nan,
      'annual_traded_notional':float(d.traded_fraction.sum()*4/n_quarters),'mean_cash_weight':float(d.cash_weight.mean()),
      'min_cash_weight':float(d.cash_weight.min()),'blocked_orders':int(d.blocked_orders.sum()),
      'end_held_stocks':int(d.held_stocks.iloc[-1])}
