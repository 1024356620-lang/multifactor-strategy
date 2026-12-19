"""Post-hoc audit of the earnings screen using saved holdings and signals."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from earnings_change import engine,out,root,pd,np,styles,rank,first,names

def run():
    engine.out=out
    m,_=engine.prepare()
    panel=pd.read_parquet(out/'signals.parquet')
    targets=pd.read_csv(out/'targets.csv')
    old=pd.read_parquet(root/'liquidity/targets.parquet').query("scheme=='lv_low_turn'")
    ic=pd.read_csv(out/'ic.csv').query("scheme=='roe_stable'").set_index('quarter')
    rows=[]
    for i,t in engine.S.iloc[1:].iterrows():
        if t.quarter<first:continue
        g=panel[panel.quarter==t.quarter].set_index('symbol')
        ix=[m.lookup[s] for s in g.index]
        start=m.dates.get_loc(t.entry_date)
        last=t.quarter in ['2025Q3','2026Q3']
        end=m.dates.get_loc(t.exit_date if last else engine.S.loc[i+1,'entry_date'])
        y=pd.Series(m.data['close' if last else 'open'][end,ix]/m.data['open'][start,ix]-1,index=g.index)
        y=y.where((m.data['volume'][start,ix]>0)&(m.data['volume'][end,ix]>0))
        if t.quarter=='2023Q2' and '000540.XSHE' in g.index:y.loc['000540.XSHE']=-1
        cols=styles+['roe','profit']
        valid=g[cols+['roe_stable','sector','stat']].notna().all(axis=1)&(g.amount>0)&np.isfinite(y)
        def partial(mask,nonlinear=False):
            z=g.loc[mask]
            h=np.column_stack([pd.get_dummies(z.sector,dtype=float),pd.get_dummies(z.stat,dtype=float),z[cols].apply(rank)])
            if nonlinear:
                deviation=(z.roe-z.groupby('sector').roe.transform('median')).abs()
                h=np.column_stack([h,rank(deviation),rank(z.roe.abs()),rank(z.profit.abs())])
            u=np.column_stack([z.roe_stable.rank(),y[mask].rank()])
            err=u-h@np.linalg.pinv(h)@u
            return np.corrcoef(err.T)[0,1]
        np.testing.assert_allclose(partial(valid),ic.loc[t.quarter,'partial'],atol=1e-9)
        a=set(old[old.quarter==t.quarter].symbol)
        b=set(targets[(targets.quarter==t.quarter)&(targets.scheme=='roe_stable')].symbol)
        assert len(a)==len(b)
        fresh=valid&~g.repeated.fillna(True)
        base=rank(g.lowvol)-rank(g.turnover_ratio)
        buckets=pd.qcut(g.loc[valid,'roe_stable'].rank(method='first'),5,labels=False)
        quint=y[valid].groupby(buckets).mean()
        rows.append(dict(quarter=t.quarter,coverage=g.roe_stable.notna().mean(),fresh_n=fresh.sum(),
                         fresh_ic=partial(fresh),top_half_ic=partial(valid&(base>=base.median())),
                         nonlinear_ic=partial(valid,True),
                         changed=len(a-b),added=y.loc[sorted(b-a)].mean(),removed=y.loc[sorted(a-b)].mean(),
                         missing_labels=y.loc[sorted(a^b)].isna().sum(),
                         **{'q'+str(j+1):v for j,v in quint.items()}))
    diag=pd.DataFrame(rows).set_index('quarter')
    diag.to_csv(out/'diagnostics.csv')
    print(diag.groupby(diag.index<'2025Q4').mean().round(5).T)
    d=pd.read_csv(out/'daily.csv')
    b=pd.read_csv(root/'liquidity/daily.csv').query("scheme=='lv_low_turn'")
    q=pd.read_csv(out/'quarters.csv').set_index('quarter')
    stats=[]
    for p in ['dev','review']:
        for k in ['base']+names:
            x=(b if k=='base' else d[d.scheme==k])
            x=x[(x.period==p)&(x.date>='2021-07-01')].copy()
            start=x.nav.iloc[0]/(1+x['return'].iloc[0])
            pnl=x.overnight_pnl+x.intraday_pnl-.0025*x.traded_notional
            np.testing.assert_allclose(start+pnl.cumsum(),x.nav,atol=1e-9,rtol=0)
            nav=x.nav.to_numpy()/start
            qr=(1+x['return']).groupby(pd.to_datetime(x.date).dt.to_period('Q')).prod()-1
            np.testing.assert_allclose(qr,q.loc[qr.index.astype(str),k],atol=1e-10)
            stats.append(dict(period=p,scheme=k,quarters=len(qr),annual=nav[-1]**(4/len(qr))-1,
                              sharpe=x['return'].mean()/x['return'].std()*np.sqrt(252),
                              drawdown=(nav/np.maximum.accumulate(np.r_[1,nav])[1:]-1).min(),
                              fee_bp=x.fee_fraction.mean()*2520000,gross_bp=(x['return']+x.fee_fraction).mean()*2520000))
    r=pd.DataFrame(stats)
    r.to_csv(out/'matched.csv',index=False)
    print(r.round(5).to_string(index=False))

if __name__=='__main__':
    run()
