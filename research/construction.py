"""Five fixed allocation rules. Run offline with python -I research/construction.py."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from five_groups import engine, rank, quarterly, root, np, pd
from scipy.optimize import linprog

out=root/'construction'
rules=['sector','size','both','inverse','buffer']

def quota(groups,n):
    a=pd.get_dummies(groups,dtype=float).T
    ideal=a.sum(axis=1)*n/len(groups)
    count=np.floor(ideal).astype(int)
    extras=(ideal-count).sort_values(ascending=False,kind='stable').index[:n-count.sum()]
    count.loc[extras]+=1
    return a.to_numpy(),count.to_numpy()

def constrained(score,*parts):
    a=np.vstack([p[0] for p in parts])
    b=np.concatenate([p[1] for p in parts])
    # Bipartite group incidence has integral vertices. Check integrality explicitly.
    fit=linprog(-score.to_numpy(),A_eq=a,b_eq=b,bounds=(0,1),method='highs-ds')
    assert fit.success,fit.message
    flag=fit.x.round()
    np.testing.assert_allclose(flag,fit.x,atol=1e-8)
    np.testing.assert_array_equal(a@flag,b)
    return score.index[flag==1]

def inverse(m,t,ids):
    i=m.dates.get_loc(t.signal_date)
    c=pd.DataFrame(m.data['close'][i-60:i+1,[m.lookup[k] for k in ids]],columns=ids)
    if '601868.XSHG' in ids and pd.Timestamp('2021-09-28')<=t.signal_date<pd.Timestamp('2021-12-27'):
        c.loc[m.dates[i-60:i+1]<'2021-09-28','601868.XSHG']=np.nan
    vol=c.where(c>0).pct_change(fill_method=None).iloc[1:].std(skipna=False)
    vol=vol.where(vol>0)
    raw=1/vol.fillna(vol.median())
    # Redistribute above twice equal weight to avoid concentration in stale names.
    w=raw/raw.sum()
    limit=2/len(ids)
    while w.max()>limit+1e-12:
        w=w.clip(upper=limit)
        free=w<limit
        w.loc[free]*=(1-w[~free].sum())/w[free].sum()
    return w

def targets(m,f):
    old=pd.read_parquet(root/'liquidity/targets.parquet').query("scheme=='lv_low_turn'")
    prev=set()
    rows=[];exposure=[]
    for t in engine.S.iloc[1:].itertuples(index=False):
        if t.quarter=='2025Q4':
            prev=set()
        g=f[f.quarter==t.quarter].set_index('symbol').sort_index()
        cap=g.circulating_market_cap
        assert (cap>0).all() and g.sector.notna().all() and g.date.eq(t.signal_date).all()
        size=pd.qcut(cap.rank(method='first'),5,labels=False)
        score=(rank(g.lowvol)-rank(g.turnover_ratio))/2
        order=score.sort_values(ascending=False,kind='stable').index
        n=len(order)//4
        base=order[:n]
        assert set(base)==set(old[old.quarter==t.quarter].symbol)
        sec,sz=quota(g.sector,n),quota(size,n)
        keep=order[:int(.30*len(g))]
        keep=keep[keep.isin(prev)]
        buf=keep.append(order[~order.isin(keep)])[:n]
        prev=set(buf)
        ids=dict(base=base,sector=constrained(score,sec),size=constrained(score,sz),
                 both=constrained(score,sec,sz),inverse=base,buffer=buf)
        for k,s in ids.items():
            w=inverse(m,t,s) if k=='inverse' else pd.Series(1/n,index=s)
            assert len(s)==n and s.is_unique and abs(w.sum()-1)<1e-10
            full=w.reindex(g.index,fill_value=0)
            def gap(group):
                return (full-1/len(g)).groupby(group).sum().abs().sum()/2
            exposure.append(dict(quarter=t.quarter,scheme=k,sector_gap=gap(g.sector),
                                 size_gap=gap(size),log_cap_gap=(full-1/len(g))@np.log(cap),
                                 changed=len(set(s)-set(base)),max_weight=w.max(),score=full@score))
            if k!='base':
                rows.append(pd.DataFrame(dict(**t._asdict(),scheme=k,symbol=s,weight=w.values)))
    return pd.concat(rows,ignore_index=True),pd.DataFrame(exposure)

def run():
    out.mkdir(exist_ok=True)
    engine.out=out
    m,f=engine.prepare()
    tar,expo=targets(m,f)
    assert len(tar)==15620
    base=pd.read_csv(root/'liquidity/daily.csv',parse_dates=['date']).query("scheme=='lv_low_turn'")
    pool=pd.read_csv(root/'dynamic/daily.csv',parse_dates=['date']).query("scheme=='market_equal'")
    stats=[];daily=[];quarters=[]
    for p,mask in [('dev',tar.quarter<'2025Q4'),('review',tar.quarter>='2025Q4')]:
        benchmark=pool[pool.period==p].set_index('date')['return']
        q=pd.DataFrame()
        for k in ['base']+rules:
            if k=='base':
                d=base[base.period==p]
            else:
                d,tr,_=engine.simulate(m,tar[mask & (tar.scheme==k)],'delta',25)
                cash=1+(-tr.quantity_change*tr.price-tr.fee).groupby(tr.date).sum().reindex(d.date,fill_value=0).cumsum()
                assert d.cash.min()>-1e-9
                for x,y in [(cash,d.cash),(d.nav,d.cash+d.positions_value),(d.fee,d.traded_notional*.0025),
                            (np.diff(np.r_[1,d.nav]),d.overnight_pnl+d.intraday_pnl-d.fee)]:
                    np.testing.assert_allclose(x,y,rtol=0,atol=1e-9)
                daily.append(d.assign(period=p,scheme=k))
            assert list(d.date)==list(benchmark.index)
            active=d.set_index('date')['return']-benchmark
            q[k]=quarterly(d)
            e=expo[(expo.scheme==k)&expo.quarter.isin(q.index)].drop(columns=['scheme','quarter']).mean()
            stats.append(dict(period=p,scheme=k,**engine.metrics(d),**e.to_dict(),
                              tracking=active.std()*np.sqrt(252),IR=active.mean()/active.std()*np.sqrt(252)))
        delta=q[rules].sub(q.base,axis=0)
        assert len(q)==(21 if p=='dev' else 4) and not q.isna().any().any()
        width=np.full(len(rules),np.nan)
        if p=='dev':
            starts=np.random.default_rng(20261219).integers(21,size=(10000,6,1))
            idx=((starts+np.arange(4))%21).reshape(10000,24)[:,:21]
            err=delta.to_numpy()[idx].mean(1)-delta.mean().to_numpy()
            sd=err.std(0,ddof=1)
            width=sd*np.quantile(abs(err/sd).max(1),.95)
        for j,k in enumerate(rules):
            x=delta[k]
            stats[j-len(rules)].update(mean_delta=x.mean(),wins=int((x>0).sum()),
                                       lo=x.mean()-width[j],hi=x.mean()+width[j])
        quarters.append(q.assign(period=p))
    tar.to_csv(out/'targets.csv',index=False)
    expo.to_csv(out/'exposure.csv',index=False)
    pd.concat(daily).to_csv(out/'daily.csv',index=False)
    pd.concat(quarters).to_csv(out/'quarters.csv',index_label='quarter')
    r=pd.DataFrame(stats)
    r.to_csv(out/'summary.csv',index=False)
    print(r[['period','scheme','total_return','annual_return_quarter_span','daily_sharpe','daily_max_drawdown',
             'annual_traded_notional','sector_gap','size_gap','tracking','IR','wins','mean_delta','lo','hi']].round(5).to_string(index=False))

if __name__=='__main__':
    run()
