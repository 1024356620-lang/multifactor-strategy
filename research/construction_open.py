"""Alternative opening eligibility only. Closing liquidation policy stays fixed."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from construction import root,out,engine,pd,np,rules,quarterly

def run():
    engine.out=out
    m,_=engine.prepare()
    base=pd.read_parquet(root/'liquidity/targets.parquet').query("scheme=='lv_low_turn'").assign(scheme='base')
    others=pd.read_csv(out/'targets.csv',parse_dates=['signal_date','entry_date','exit_date'])
    t=pd.concat([base,others],ignore_index=True)
    old=pd.read_csv(out/'summary.csv').set_index(['period','scheme'])
    rows=[];events=[]
    for p,mask in [('dev',t.quarter<'2025Q4'),('review',t.quarter>='2025Q4')]:
        for k in ['base']+rules:
            d,tr,_=engine.simulate(m,t[mask & (t.scheme==k)],'delta',25,open_proxy='unpaused')
            cash=1+(-tr.quantity_change*tr.price-tr.fee).groupby(tr.date).sum().reindex(d.date,fill_value=0).cumsum()
            np.testing.assert_allclose(d.cash,cash,atol=1e-9,rtol=0)
            np.testing.assert_allclose(d.fee,.0025*d.traded_notional,atol=1e-10,rtol=0)
            quarterly(d)
            x=tr[tr.phase=='rebalance_open'].copy()
            i=m.dates.get_indexer(x.date)
            j=x.symbol.map(m.lookup).to_numpy()
            v={h:a[i,j] for h,a in m.data.items()}
            assert (v['paused']==0).all() and (v['open']>0).all()
            bad=~((v['amount']>0)&(v['volume']>0)&np.isfinite(v['high'])&np.isfinite(v['low'])&
                  ~np.isclose(v['high'],v['low'],rtol=1e-8,atol=1e-10))
            events.append(x.loc[bad,['date','symbol','side','notional']].assign(period=p,scheme=k))
            s=engine.metrics(d)
            a=old.loc[(p,k)]
            rows.append(dict(period=p,scheme=k,exceptions=int(bad.sum()),
                             annual=s['annual_return_quarter_span'],change=s['annual_return_quarter_span']-a.annual_return_quarter_span,
                             drawdown=s['daily_max_drawdown'],sharpe=s['daily_sharpe']))
    r=pd.DataFrame(rows)
    r.to_csv(out/'open_proxy.csv',index=False)
    pd.concat(events).to_csv(out/'open_exceptions.csv',index=False)
    print(r.round(6).to_string(index=False))

if __name__=='__main__':
    run()
