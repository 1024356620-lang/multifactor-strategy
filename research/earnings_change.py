"""Frozen yearly report comparisons. Use only snapshots known at signal time."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from new_signals import engine,root,np,pd,rank,styles,residual
from new_signal_test import run as test
from zipfile import ZipFile

out=root/'earnings_change'
names=['roe_gain','roe_stable','accel']
first='2021Q3'

def reports():
    with ZipFile(engine.root/'data/PITFUND500.zip') as z:
        a=pd.read_csv(z.open('fund.csv'),parse_dates=['date','asof','i_statDate','i_pubDate'])
    assert (a['asof']<a.date).all() and not a.duplicated(['date','code']).any()
    a=a[a.i_statDate.le(a.i_pubDate)&a.i_pubDate.le(a['asof'])].sort_values('date')
    history={}; rows=[]
    for r in a.itertuples():
        # Link the code rename only. Do not splice financial statements across mergers.
        code='302132.XSHE' if r.code=='300114.XSHE' else r.code
        prev=history.get((code,r.i_statDate-pd.DateOffset(years=1)))
        sym='601868.XSHG' if code=='600068.XSHG' else code
        rows.append(dict(symbol=sym,date=r.date,stat=r.i_statDate,pub=r.i_pubDate,asof=r.asof,
                         roe=r.i_roe,profit=r.i_inc_net_profit_year_on_year,
                         prior_date=prev.date if prev else pd.NaT,prior_stat=prev.i_statDate if prev else pd.NaT,
                         prior_roe=prev.i_roe if prev else np.nan,
                         prior_profit=prev.i_inc_net_profit_year_on_year if prev else np.nan,
                         repeated=(code,r.i_statDate) in history))
        history[code,r.i_statDate]=r
    h=pd.DataFrame(rows).replace([np.inf,-np.inf],np.nan)
    prior=h.dropna(subset=['prior_date'])
    assert (prior.prior_date<prior.date).all() and (prior.prior_stat+pd.DateOffset(years=1)==prior.stat).all()
    h['roe_gain']=h.roe-h.prior_roe
    h['roe_stable']=-h.roe_gain.abs()
    h['accel']=h.profit-h.prior_profit
    return h

def run():
    out.mkdir(exist_ok=True)
    engine.out=out
    m,f=engine.prepare()
    f=f[f.quarter>='2020Q3'].merge(reports(),on=['date','symbol'],how='left',validate='one_to_one')
    assert len(f)==12499 and f.loc[f.quarter<first,names].isna().all().all()
    old=pd.read_parquet(root/'liquidity/targets.parquet').query("scheme=='lv_low_turn'")
    targets=[]
    for t in engine.S.iloc[1:].itertuples(index=False):
        g=f[f.quarter==t.quarter].set_index('symbol').sort_index()
        s=rank(g.lowvol)-rank(g.turnover_ratio)
        n=len(g)//4
        assert set(s.nlargest(n).index)==set(old[old.quarter==t.quarter].symbol)
        for k in names:
            extra=rank(g[k]) if g[k].count() else 0.
            ids=((s+extra)/3).sort_values(ascending=False,kind='stable').index[:n]
            targets.append(pd.DataFrame(dict(**t._asdict(),scheme=k,symbol=ids,weight=1/n)))
    f.to_parquet(out/'signals.parquet',index=False)
    pd.concat(targets).to_csv(out/'targets.csv',index=False)
    rows=[]
    for i,t in engine.S.iloc[1:].iterrows():
        if t.quarter<first:continue
        g=f[f.quarter==t.quarter].set_index('symbol')
        ix=[m.lookup[c] for c in g.index]
        start=m.dates.get_loc(t.entry_date)
        last=t.quarter in ['2025Q3','2026Q3']
        end=m.dates.get_loc(t.exit_date if last else engine.S.loc[i+1,'entry_date'])
        y=m.data['close' if last else 'open'][end,ix]/m.data['open'][start,ix]-1
        y[~((m.data['volume'][start,ix]>0)&(m.data['volume'][end,ix]>0))]=np.nan
        if t.quarter=='2023Q2':y[g.index=='000540.XSHE']=-1
        for k in names:
            cols=styles+['roe','profit']
            mask=g[cols+[k,'sector','stat']].notna().all(axis=1)&(g.amount>0)&np.isfinite(y)
            z=g.loc[mask]
            h=np.column_stack([pd.get_dummies(z.sector,dtype=float),pd.get_dummies(z.stat,dtype=float),z[cols].apply(rank)])
            a=z[k].rank().to_numpy()
            b=pd.Series(y[mask]).rank().to_numpy()
            pc=np.corrcoef(residual(a,h),residual(b,h))[0,1]
            assert np.isfinite(pc)
            rows.append(dict(quarter=t.quarter,scheme=k,eligible=len(g),available=g[k].count(),
                             n=len(z),raw=np.corrcoef(a,b)[0,1],partial=pc))
    pd.DataFrame(rows).to_csv(out/'ic.csv',index=False)
    test(out,names,first)

if __name__=='__main__':
    run()
