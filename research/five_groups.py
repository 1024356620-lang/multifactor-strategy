"""Fixed five-group inclusion test against archived low volatility + low turnover."""
import sys
from pathlib import Path

def offline(event,args):
    if event.startswith('socket.'):
        raise PermissionError('offline')

sys.addaudithook(offline)
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import dynamic_run as engine
from extension import rank,funds

root=engine.root/'results'
dst=root/'five_groups'

def targets(f):
    prior=pd.read_parquet(root/'liquidity/targets.parquet').query("scheme=='lv_low_turn'")
    four=pd.read_parquet(root/'fundamental/targets.parquet').query("scheme=='four'")
    rows=[]
    for _,t in engine.S.iloc[1:].iterrows():
        g=f[f.quarter==t.quarter].set_index('symbol').sort_index()
        assert g.index.is_unique and g.sector.notna().all() and (g.date==t.signal_date).all()
        n=len(g)//4
        v={k:g.groupby('sector')[k].transform(rank) for k in ['EP','BP','ROE','debt','sales','profit']}
        sleeves=pd.DataFrame(dict(lv=rank(g.lowvol),value=(v['EP']+v['BP'])/2,
                                   quality=(v['ROE']+v['debt'])/2,growth=(v['sales']+v['profit'])/2))
        def order(score):
            return score.sort_values(ascending=False,kind='stable').index
        assert set(order(sleeves.mean(axis=1))[:n])==set(four[four.quarter==t.quarter].symbol)
        sleeves['low_turn']=-rank(g.turnover_ratio)
        base=order(sleeves[['lv','low_turn']].mean(axis=1))[:n]
        assert set(base)==set(prior[prior.quarter==t.quarter].symbol)
        counts=g.loc[base,'sector'].value_counts()
        ranked=order(sleeves.mean(axis=1))
        sector=g.loc[ranked,'sector']
        locked=sector[sector.groupby(sector).cumcount()<sector.map(counts).fillna(0)].index
        assert g.loc[locked,'sector'].value_counts().to_dict()==counts.to_dict()
        for name,ids in [('five',ranked[:n]),('locked',locked)]:
            assert len(ids)==n and ids.is_unique
            rows.append(pd.DataFrame(dict(**t.to_dict(),scheme=name,symbol=ids,weight=1/n,
                                          changed=len(set(ids)-set(base)))))
    return pd.concat(rows,ignore_index=True)

def quarterly(d):
    q=(1+d['return']).groupby(d.date.dt.to_period('Q')).prod()-1
    q.index=q.index.astype(str)
    np.testing.assert_allclose((1+q).prod(),d.nav.iloc[-1],atol=1e-10,rtol=0)
    return q

def run():
    dst.mkdir(exist_ok=True)
    engine.out=dst
    market,f=engine.prepare()
    t=targets(funds(f[f.quarter>='2020Q3'].copy(),dst))
    assert len(t)==6248
    archive=pd.read_csv(root/'liquidity/daily.csv',parse_dates=['date']).query("scheme=='lv_low_turn'")
    saved=pd.read_csv(root/'liquidity/paired.csv').query("scheme=='lv_low_turn'").set_index('quarter').net
    daily=[];stats=[];quarters=[]
    for period,mask in [('dev',t.quarter<'2025Q4'),('review',t.quarter>='2025Q4')]:
        base=archive[archive.period==period]
        q=pd.DataFrame({'base':quarterly(base)})
        np.testing.assert_allclose(q.base,saved.loc[q.index],atol=1e-12)
        stats.append(dict(period=period,scheme='base',**engine.metrics(base)))
        for k,b in t[mask].groupby('scheme'):
            d,tr,_=engine.simulate(market,b,'delta',25)
            assert list(d.date)==list(base.date) and d.cash.min()>-1e-9
            cash=1+(-tr.quantity_change*tr.price-tr.fee).groupby(tr.date).sum().reindex(d.date,fill_value=0).cumsum()
            for x,y in [(cash,d.cash),(d.nav,d.cash+d.positions_value),(d.fee,.0025*d.traded_notional),
                        (np.diff(np.r_[1,d.nav]),d.overnight_pnl+d.intraday_pnl-d.fee)]:
                np.testing.assert_allclose(x,y,atol=1e-9,rtol=0)
            q[k]=quarterly(d)
            stats.append(dict(period=period,scheme=k,**engine.metrics(d),
                              replaced=b.groupby('quarter').changed.first().mean()))
            daily.append(d.assign(period=period,scheme=k))
        diff=q[['five','locked']].sub(q.base,axis=0)
        assert np.isfinite(diff).all().all() and len(diff)==(21 if period=='dev' else 4)
        width=np.full(2,np.nan)
        if period=='dev':
            starts=np.random.default_rng(20261219).integers(21,size=(10000,6,1))
            idx=((starts+np.arange(4))%21).reshape(10000,24)[:,:21]
            err=diff.to_numpy()[idx].mean(1)-diff.mean().to_numpy()
            sd=err.std(0,ddof=1)
            width=sd*np.quantile(abs(err/sd).max(1),.95)
        for j,k in enumerate(diff):
            x=diff[k]
            q[k+'_delta']=x
            stats[-2+j].update(mean_delta=x.mean(),wins=int((x>0).sum()),
                               lo=x.mean()-width[j],hi=x.mean()+width[j])
        quarters.append(q.assign(period=period))
    t.to_csv(dst/'targets.csv',index=False)
    pd.concat(daily).to_csv(dst/'daily.csv',index=False)
    pd.concat(quarters).to_csv(dst/'quarters.csv',index_label='quarter')
    results=pd.DataFrame(stats)
    results.to_csv(dst/'summary.csv',index=False)
    print(results.round(5).to_string(index=False))

if __name__=='__main__':
    run()
