"""Fixed hypotheses in extension_protocol.md. No model selection."""
import numpy as np
import pandas as pd
from dynamic_run import prepare,S,out,root,simulate,metrics
from increment import residual
from zipfile import ZipFile
import sys
styles=['reversal','ma_ratio','lowvol','circulating_market_cap','turnover_ratio','amount']
def rank(x):
    return ((x.rank()-.5)/x.count()-.5).fillna(0)
def ci(x):
    n=len(x)
    if n<12:return [np.nan,np.nan]
    i=np.random.default_rng(20261219).integers(n,size=(10000,(n+3)//4,1))
    return np.quantile(x[((i+np.arange(4))%n).reshape(10000,-1)[:,:n]].mean(1),[.025,.975])
def funds(f,dst):
    with ZipFile(root/'data/PITFUND500.zip') as z:
        a=pd.read_csv(z.open('fund.csv'),parse_dates=['date','asof','i_pubDate','b_pubDate','i_statDate','b_statDate'])
    assert len(a)==12500 and a.groupby('date').code.nunique().eq(500).all()
    for k in ['i','b']:
        bad=a[k+'_pubDate'].isna()|(a[k+'_pubDate']>a['asof'])|a[k+'_statDate'].isna()|(a[k+'_statDate']>a[k+'_pubDate'])
        a.loc[bad,a.columns.str.startswith(k+'_')]=np.nan
    assert (a['asof']<a.date).all()
    a.loc[(a.code=='600068.XSHG')&(a.date<'2021-09-28'),'code']='601868.XSHG'
    a.loc[a.code=='300114.XSHE','code']='302132.XSHE'
    a['EP']=1/a.v_pe_ratio.replace(0,np.nan)
    a['BP']=1/a.v_pb_ratio.replace(0,np.nan)
    a['ROE']=a.i_roe
    a['debt']=-a.b_total_liability/a.b_total_assets.where(a.b_total_assets>0)
    a['sales']=a.i_inc_revenue_year_on_year
    a['profit']=a.i_inc_net_profit_year_on_year
    a=a.replace([np.inf,-np.inf],np.nan)
    a.groupby('date')[['EP','BP','ROE','debt','sales','profit']].count().to_csv(dst/'available.csv')
    f=f.merge(a.rename(columns={'code':'symbol'}),on=['date','symbol'],how='left',validate='one_to_one')
    assert f['asof'].notna().all()
    return f
def test(mode):
    m,f=prepare()
    dst=out.parent/mode
    dst.mkdir(exist_ok=True)
    f=f[f.quarter>='2020Q3'].copy()
    if mode=='fundamental':f=funds(f,dst)
    archived=pd.read_csv(out/'quarter.csv',index_col=0)
    lv=pd.read_parquet(out/'targets.parquet').query("scheme=='lowvol_only'")
    rows=[];ic=[]
    for i,t in S.iloc[1:].iterrows():
        g=f[f.quarter==t.quarter].set_index('symbol')
        x=g[styles].apply(rank)
        ind=pd.get_dummies(g.sector,dtype=float)
        lvscore=x.lowvol
        if mode=='liquidity':
            amt=residual(x.amount.values,np.column_stack([ind,x.drop(columns='amount')]))
            cond=pd.Series(amt,index=x.index).where((g.amount>0)&g.turnover_ratio.notna())
            signals={'low_turn':-x.turnover_ratio,'conditional_amount':rank(cond),'low_amount':-rank(g.amount.where(g.amount>0))}
        else:
            signals={k:g.groupby('sector')[k].transform(rank) for k in ['EP','BP','ROE','debt','sales','profit']}
        models={**signals,**{'lv_'+k:(v+lvscore)/2 for k,v in signals.items()}}
        if mode=='fundamental':
            sleeves=pd.DataFrame({'lv':lvscore,'value':(signals['EP']+signals['BP'])/2,'quality':(signals['ROE']+signals['debt'])/2,'growth':(signals['sales']+signals['profit'])/2})
            models['four']=sleeves.mean(axis=1)
            for k in sleeves:models['omit_'+k]=sleeves.drop(columns=k).mean(axis=1)
        base=set(lv[lv.quarter==t.quarter].symbol)
        n=len(g)//4
        assert len(base)==n
        for k,v in models.items():
            assert v.notna().all()
            symbols=v.sort_values(ascending=False,kind='stable').index[:n]
            rows.append(pd.DataFrame(dict(**t.to_dict(),scheme=k,symbol=symbols,weight=1/n,overlap=len(base.intersection(symbols))/n)))
        # No forward information enters targets above.
        idx=[m.lookup[c] for c in g.index]
        start=m.dates.get_loc(t.entry_date)
        last=t.quarter in ['2025Q3','2026Q3']
        end=m.dates.get_loc(t.exit_date if last else S.loc[i+1,'entry_date'])
        y=m.data['close' if last else 'open'][end,idx]/m.data['open'][start,idx]-1
        y[(~(m.data['volume'][start,idx]>0))|(~(m.data['volume'][end,idx]>0))]=np.nan
        if t.quarter=='2023Q2':y[g.index=='000540.XSHE']=-1
        valid=np.isfinite(y)&g.turnover_ratio.notna()&(g.amount>0)
        for k,v in signals.items():
            mask=valid.copy()
            if mode=='fundamental':mask &= g[k].notna()
            omit={'low_turn':'turnover_ratio','low_amount':'amount','conditional_amount':'amount'}.get(k)
            controls=[s for s in styles if s!=omit]
            a=x.loc[mask,controls]
            h=np.column_stack([pd.get_dummies(g.loc[mask,'sector'],dtype=float),a])
            u,b=v[mask].rank().values,pd.Series(y[mask]).rank().values
            pc=np.corrcoef(residual(u,h),residual(b,h))[0,1]
            ic.append([t.quarter,k,len(u),np.corrcoef(u,b)[0,1],pc])
    tar=pd.concat(rows,ignore_index=True)
    tar.to_parquet(dst/'targets.parquet',index=False)
    z=pd.DataFrame(ic,columns=['quarter','factor','n','raw','partial'])
    z.to_csv(dst/'ic.csv',index=False)
    stats=[];qrows=[];daily=[]
    for period,sub in tar.groupby(np.where(tar.quarter<'2025Q4','dev','review')):
        for k,b in sub.groupby('scheme'):
            d,tr,_=simulate(m,b,'delta',25)
            assert d.cash.min()>-1e-9
            cash=1+(-tr.quantity_change*tr.price-tr.fee).groupby(tr.date).sum().reindex(d.date,fill_value=0).cumsum()
            np.testing.assert_allclose(cash,d.cash,atol=1e-9)
            q=(1+d['return']).groupby(d.date.dt.to_period('Q')).prod()-1
            q.index=q.index.astype(str)
            delta=(q-archived.loc[q.index,'lowvol_only']).values
            assert abs((1+q).prod()-d.nav.iloc[-1])<1e-9
            stats.append(dict(period=period,scheme=k,**metrics(d),overlap=b.groupby('quarter').overlap.first().mean(),mean_delta=delta.mean(),wins=(delta>0).sum(),lo=ci(delta)[0],hi=ci(delta)[1]))
            qrows.append(pd.DataFrame(dict(quarter=q.index,scheme=k,net=q.values,vs_lv=delta)))
            daily.append(d.assign(period=period,scheme=k))
    pd.concat(daily,ignore_index=True).to_csv(dst/'daily.csv',index=False)
    pd.concat(qrows,ignore_index=True).to_csv(dst/'paired.csv',index=False)
    r=pd.DataFrame(stats)
    r.to_csv(dst/'summary.csv',index=False)
    print(r[['period','scheme','annual_return_quarter_span','daily_sharpe','daily_max_drawdown','annual_traded_notional','overlap','wins','mean_delta','lo','hi']].round(4).to_string(index=False))
    print(z.groupby([z.quarter<'2025Q4','factor'])[['raw','partial']].mean().round(4))
if __name__=='__main__':
    assert sys.argv[1] in ('liquidity','fundamental')
    test(sys.argv[1])
