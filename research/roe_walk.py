"""Nested out-of-time ROE stability models, no grid or model choice."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from earnings_change import engine,root,np,pd,rank,styles
from five_groups import quarterly

out=root/'roe_walk'
models={'linear':1,'curve':2,'interaction':4}
tests=[('curve','linear'),('interaction','curve'),('interaction','base'),('interaction','fixed')]

def features(g):
    x=rank(g.lowvol)
    w=-rank(g.turnover_ratio)
    s=rank(g.roe_stable).where(g.roe_stable.notna())
    return x+w,pd.DataFrame(dict(s=s,s2=s*s,s_vol=s*x,s_turn=s*w))

def label(m,t,nxt,g):
    end=t.exit_date if t.quarter in ('2025Q3','2026Q3') else nxt.entry_date
    i,j=m.dates.get_loc(t.entry_date),m.dates.get_loc(end)
    ix=[m.lookup[s] for s in g.index]
    p=m.data['close' if end==t.exit_date else 'open'][j,ix]
    y=pd.Series(p/m.data['open'][i,ix]-1,index=g.index)
    y=y.where((m.data['volume'][i,ix]>0)&(m.data['volume'][j,ix]>0))
    if t.quarter=='2023Q2' and '000540.XSHE' in y.index:y.loc['000540.XSHE']=-1
    return y,end

def design(g,y):
    cols=styles+['roe','profit']
    a=g.loc[g[cols+['sector','stat','roe_stable']].notna().all(axis=1)&(g.amount>0)&np.isfinite(y)]
    z=np.column_stack([pd.get_dummies(a.sector,dtype=float),pd.get_dummies(a.stat,dtype=float),
                       a[cols].apply(rank),rank(a.roe.abs()),rank(a.profit.abs()),
                       rank((a.roe-a.groupby('sector').roe.transform('median')).abs())])
    return a.index,z,rank(y.loc[a.index]).to_numpy()

def generate(m):
    f=pd.read_parquet(root/'earnings_change/signals.parquet')
    saved=pd.read_csv(root/'earnings_change/targets.csv').query("scheme=='roe_stable'")
    base=pd.read_parquet(root/'liquidity/targets.parquet').query("scheme=='lv_low_turn'")
    schedule=list(engine.S.query("quarter>='2021Q3'").itertuples(index=False))
    fits=[];rows=[];coefs=[];ics=[]
    for i,t in enumerate(schedule):
        g=f[f.quarter==t.quarter].set_index('symbol').sort_index()
        assert g.date.eq(t.signal_date).all() and g.index.is_unique
        initial,x=features(g)
        scores={'base':initial,'fixed':(initial+x.s.fillna(0))/3}
        train=fits[:max(0,i-1)]
        if len(train)>=6:
            assert max(r['end'] for r in train)<t.signal_date
            for k,n in models.items():
                b=np.mean([r[k] for r in train],axis=0)
                pred=x.iloc[:,:n]@b
                scores[k]=(initial+rank(pred))/3
                coefs.append(dict(quarter=t.quarter,model=k,train_n=len(train),last_label=train[-1]['end'],
                                  signal=t.signal_date,**dict(zip(x.columns,b))))
            for k,v in scores.items():
                ids=v.sort_values(ascending=False,kind='stable').index[:len(g)//4]
                if k in ('base','fixed'):
                    old=base if k=='base' else saved
                    assert set(ids)==set(old[old.quarter==t.quarter].symbol)
                rows.append(pd.DataFrame(dict(**t._asdict(),scheme=k,symbol=ids,weight=1/len(ids))))
        # No label for this forecast is used in the current or next prediction.
        y,end=label(m,t,schedule[i+1] if i+1<len(schedule) else None,g)
        ix,z,target=design(g,y)
        data=np.column_stack([target,x.loc[ix]])
        u=data-z@np.linalg.lstsq(z,data,rcond=None)[0]
        fit={'end':end}
        for k,n in models.items():
            fit[k]=np.linalg.lstsq(u[:,1:n+1],u[:,0],rcond=None)[0]
            assert np.isfinite(fit[k]).all()
        fits.append(fit)
        if len(train)>=6:
            ics.append(dict(quarter=t.quarter,n=len(ix),**{k:v.loc[ix].corr(y.loc[ix],method='spearman') for k,v in scores.items()}))
    tar=pd.concat(rows,ignore_index=True)
    assert tar.quarter.nunique()==14 and len(tar)==8750
    tar.to_csv(out/'targets.csv',index=False)
    pd.DataFrame(coefs).to_csv(out/'coefficients.csv',index=False)
    pd.DataFrame(ics).to_csv(out/'ic.csv',index=False)
    return tar

def run():
    out.mkdir(exist_ok=True)
    engine.out=out
    m,_=engine.prepare()
    tar=generate(m)
    history=[];stats=[];qs=[];comparisons=[]
    for p,sel in [('dev',tar.quarter<'2025Q4'),('review',tar.quarter>='2025Q4')]:
        q=pd.DataFrame()
        for k,b in tar[sel].groupby('scheme'):
            if p=='review' and k in ('base','fixed'):
                path,scheme=('liquidity','lv_low_turn') if k=='base' else ('earnings_change','roe_stable')
                d=pd.read_csv(root/path/'daily.csv',parse_dates=['date'])
                d=d[(d.period==p)&(d.scheme==scheme)].copy()
            else:
                d,tr,_=engine.simulate(m,b,'delta',25)
                cash=1+(-tr.quantity_change*tr.price-tr.fee).groupby(tr.date).sum().reindex(d.date,fill_value=0).cumsum()
                np.testing.assert_allclose(cash,d.cash,atol=1e-9,rtol=0)
            assert d.cash.min()>-1e-9 and d.date.iloc[0]==b.signal_date.min()
            np.testing.assert_allclose(d.nav,d.cash+d.positions_value,atol=1e-9,rtol=0)
            np.testing.assert_allclose(np.diff(np.r_[1,d.nav]),d.overnight_pnl+d.intraday_pnl-.0025*d.traded_notional,atol=1e-9,rtol=0)
            q[k]=quarterly(d)
            stats.append(dict(period=p,scheme=k,**engine.metrics(d)))
            history.append(d.assign(period=p,scheme=k))
        assert np.isfinite(q).all().all() and len(q)==(10 if p=='dev' else 4)
        qs.append(q.assign(period=p))
        diff=np.column_stack([q[a]-q[b] for a,b in tests])
        width=np.full(len(tests),np.nan)
        if p=='dev':
            starts=np.random.default_rng(20261219).integers(10,size=(10000,3,1))
            idx=((starts+np.arange(4))%10).reshape(10000,-1)[:,:10]
            err=diff[idx].mean(1)-diff.mean(0)
            sd=err.std(0,ddof=1)
            width=sd*np.quantile(abs(err/sd).max(1),.95)
        for j,(a,b) in enumerate(tests):
            x=diff[:,j]
            comparisons.append(dict(period=p,model=a,ref=b,mean_bp=x.mean()*1e4,wins=(x>0).sum(),
                                    lo_bp=(x.mean()-width[j])*1e4,hi_bp=(x.mean()+width[j])*1e4))
    pd.concat(history).to_csv(out/'daily.csv',index=False)
    pd.concat(qs).to_csv(out/'quarters.csv',index_label='quarter')
    s=pd.DataFrame(stats)
    s.to_csv(out/'summary.csv',index=False)
    j=pd.DataFrame(comparisons)
    j.to_csv(out/'comparisons.csv',index=False)
    print(s[['period','scheme','annual_return_quarter_span','daily_sharpe','daily_max_drawdown','annual_traded_notional','end_held_stocks']].round(5).to_string(index=False))
    print(j.round(2).to_string(index=False))

if __name__=='__main__':
    run()
