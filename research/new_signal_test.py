"""Paired three-factor tests. Six simultaneous development intervals."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from new_signals import engine,root,out,names,np,pd,rank
from five_groups import quarterly

def run(out=out,names=names,first='2020Q3'):
    engine.out=out
    m,_=engine.prepare()
    targets=pd.read_csv(out/'targets.csv',parse_dates=['signal_date','entry_date','exit_date'])
    panel=pd.read_parquet(out/'signals.parquet')
    ic=pd.read_csv(out/'ic.csv').pivot(index='quarter',columns='scheme',values='partial')[names]
    old=pd.read_csv(root/'liquidity/daily.csv',parse_dates=['date']).query("scheme=='lv_low_turn'")
    pool=pd.read_csv(root/'dynamic/daily.csv',parse_dates=['date']).query("scheme=='market_equal'")
    expo=[]
    for q,f in panel.groupby('quarter'):
        g=f.set_index('symbol').sort_index()
        initial=rank(g.lowvol)-rank(g.turnover_ratio)
        n=len(g)//4
        base=initial.nlargest(n).index
        for k in ['base']+names:
            ids=base
            if k!='base':
                b=targets[(targets.scheme==k)&(targets.quarter==q)]
                assert (b.signal_date<b.entry_date).all() and len(b)==n
                np.testing.assert_allclose(b.weight,1/n)
                # Match the saved arithmetic mean before resolving equal scores by symbol.
                ids=((initial+rank(g[k]))/3).nlargest(n).index
                assert set(ids)==set(b.symbol)
            gap=g.loc[ids,'sector'].value_counts(normalize=True).sub(g.sector.value_counts(normalize=True),fill_value=0)
            expo.append(dict(quarter=q,scheme=k,changed=len(set(ids)-set(base)),
                             sector_gap=gap.abs().sum()/2,cap=g.loc[ids,'circulating_market_cap'].median()))
    pd.DataFrame(expo).to_csv(out/'exposure.csv',index=False)
    stats=[];daily=[];quarters=[]
    for p,mask in [('dev',targets.quarter<'2025Q4'),('review',targets.quarter>='2025Q4')]:
        market=pool[pool.period==p].set_index('date')['return']
        q=pd.DataFrame()
        for k in ['base']+names:
            if k=='base':
                d=old[old.period==p]
            else:
                d,tr,_=engine.simulate(m,targets[mask&(targets.scheme==k)],'delta',25)
                cash=1+(-tr.quantity_change*tr.price-tr.fee).groupby(tr.date).sum().reindex(d.date,fill_value=0).cumsum()
                np.testing.assert_allclose(cash,d.cash,atol=1e-9,rtol=0)
                daily.append(d.assign(period=p,scheme=k))
            assert list(d.date)==list(market.index) and d.cash.min()>-1e-9
            for a,b in [(d.cash+d.positions_value,d.nav),(d.fee,d.traded_notional*.0025),
                        (np.diff(np.r_[1,d.nav]),d.overnight_pnl+d.intraday_pnl-d.fee)]:
                np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)
            q[k]=quarterly(d)
            r=d.set_index('date')['return']
            stats.append(dict(period=p,scheme=k,**engine.metrics(d),beta=r.cov(market)/market.var(),
                              tracking=(r-market).std()*np.sqrt(252)))
        delta=q[names].sub(q.base,axis=0)
        warm=q.index<first
        if warm.any():
            np.testing.assert_allclose(delta.loc[warm],0,atol=1e-10)
        z=ic.loc[q.index[~warm]].add_prefix('ic_').join(delta.loc[~warm].add_prefix('net_'))
        assert len(q)==(21 if p=='dev' else 4) and np.isfinite(z).all().all()
        quarters.append(q.join(z).assign(period=p,warmup=warm))
        if p=='dev':
            n=len(z)
            starts=np.random.default_rng(20261219).integers(n,size=(10000,(n+3)//4,1))
            idx=((starts+np.arange(4))%n).reshape(10000,-1)[:,:n]
            err=z.to_numpy()[idx].mean(1)-z.mean().to_numpy()
            sd=err.std(0,ddof=1)
            width=sd*np.quantile(abs(err/sd).max(1),.95)
            joint=pd.DataFrame(dict(avg=z.mean(),lo=z.mean()-width,hi=z.mean()+width,wins=(z>0).sum()))
            joint.to_csv(out/'joint.csv')
            print(joint.round(6))
        else:
            print(z.mean(),(z>0).sum())
    pd.concat(quarters).to_csv(out/'quarters.csv',index_label='quarter')
    pd.concat(daily,ignore_index=True).to_csv(out/'daily.csv',index=False)
    s=pd.DataFrame(stats)
    s.to_csv(out/'summary.csv',index=False)
    print(s[['period','scheme','annual_return_quarter_span','daily_sharpe','daily_max_drawdown',
             'annual_traded_notional','beta','tracking','end_held_stocks']].round(5).to_string(index=False))

if __name__=='__main__':
    run()
