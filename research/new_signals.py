"""Frozen three-candidate screen. Write every target before reading forward labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from five_groups import root,engine,rank,pd,np
from extension import styles,residual

out=root/'new_signals'
names=['low_ivol','res_mom','pv_div']

def features(m,t,g):
    i=m.dates.get_loc(t.signal_date)
    assert i>=60 and m.dates[i+1]==t.entry_date
    ids=[m.lookup[s] for s in g.index]
    def hist(field):
        return pd.DataFrame(m.data[field][i-60:i+1,ids],columns=g.index,index=m.dates[i-60:i+1])
    c=hist('close')
    valid=(hist('volume')>0)&(c>0)
    if '601868.XSHG' in g.index and t.signal_date>=pd.Timestamp('2021-09-28'):
        valid.loc[valid.index<'2021-09-28','601868.XSHG']=False
    r=c.where(valid).pct_change(fill_method=None).iloc[1:]
    # Each stock's peer series excludes itself even when constituent coverage changes.
    peer=r.fillna(0).rsub(r.sum(axis=1),axis=0).div(r.count(axis=1)-1,axis=0).where(r.notna())
    x=peer-peer.mean()
    slope=(x*(r-r.mean())).sum()/x.pow(2).sum().replace(0,np.nan)
    err=r-r.mean()-x*slope
    np.testing.assert_allclose(err.sum(),0,atol=1e-10)
    np.testing.assert_allclose((err*x).sum(),0,atol=1e-10)
    ok=err.count()>=48
    g=g.copy()
    g['low_ivol']=-err.std().where(ok)
    g['res_mom']=err.iloc[:40].sum(min_count=32).where(ok)
    g['mom40']=r.iloc[:40].sum(min_count=32)
    amount=hist('amount')
    da=np.log(amount.where(valid&(amount>0))).diff().tail(20)
    pair=r.tail(20).where(da.notna())
    g['pv_div']=-pair.corrwith(da).where(pair.count()>=16)
    assert not np.isinf(g[names].to_numpy()).any()
    return g

def run():
    out.mkdir(exist_ok=True)
    engine.out=out
    m,f=engine.prepare()
    old=pd.read_parquet(root/'liquidity/targets.parquet').query("scheme=='lv_low_turn'")
    groups=[];targets=[]
    for t in engine.S.iloc[1:].itertuples(index=False):
        g=f[f.quarter==t.quarter].set_index('symbol').sort_index()
        assert g.date.eq(t.signal_date).all() and g.index.is_unique
        g=features(m,t,g)
        groups.append(g.reset_index())
        n=len(g)//4
        initial=rank(g.lowvol)-rank(g.turnover_ratio)
        def top(score):
            return score.sort_values(ascending=False,kind='stable').index[:n]
        assert set(top(initial))==set(old[old.quarter==t.quarter].symbol)
        for k in names:
            targets.append(pd.DataFrame(dict(**t._asdict(),scheme=k,
                symbol=top((initial+rank(g[k]))/3),weight=1/n)))
    panel=pd.concat(groups,ignore_index=True)
    tar=pd.concat(targets,ignore_index=True)
    assert len(tar)==9372 and len(panel)==12499
    panel.to_parquet(out/'signals.parquet',index=False)
    tar.to_csv(out/'targets.csv',index=False)
    rows=[]
    for i,t in engine.S.iloc[1:].iterrows():
        g=panel[panel.quarter==t.quarter].set_index('symbol')
        ix=[m.lookup[s] for s in g.index]
        start=m.dates.get_loc(t.entry_date)
        last=t.quarter in ['2025Q3','2026Q3']
        end=m.dates.get_loc(t.exit_date if last else engine.S.loc[i+1,'entry_date'])
        y=m.data['close' if last else 'open'][end,ix]/m.data['open'][start,ix]-1
        y[~((m.data['volume'][start,ix]>0)&(m.data['volume'][end,ix]>0))]=np.nan
        if t.quarter=='2023Q2':y[g.index=='000540.XSHE']=-1
        for k in names:
            cols=styles+(['mom40'] if k=='res_mom' else [])
            mask=g[cols+[k,'sector']].notna().all(axis=1)&(g.amount>0)&np.isfinite(y)
            z=g.loc[mask]
            h=np.column_stack([pd.get_dummies(z.sector,dtype=float),z[cols].apply(rank)])
            a=z[k].rank().to_numpy()
            b=pd.Series(y[mask]).rank().to_numpy()
            pc=np.corrcoef(residual(a,h),residual(b,h))[0,1]
            assert np.isfinite(pc)
            rows.append(dict(quarter=t.quarter,scheme=k,eligible=len(g),available=g[k].count(),
                             n=len(z),raw=np.corrcoef(a,b)[0,1],partial=pc))
    ic=pd.DataFrame(rows)
    ic.to_csv(out/'ic.csv',index=False)
    print(ic.groupby([ic.quarter<'2025Q4','scheme'])[['available','n','raw','partial']].mean())

if __name__=='__main__':
    run()
