"""Frozen 25 bp delta, same original order. No search. Run from repository root."""
from pathlib import Path
import pandas as pd
import numpy as np
from daily_engine import Market,simulate,metrics

D=Path(__file__).resolve().parents[1]/'results/daily_upgrade'
O=D.parent/'review'
O.mkdir(exist_ok=True)
def __getattr__(name):
    files={'F':'factor_snapshots.parquet','P':'prices_local.parquet','T':'targets.parquet'}
    if name not in files:
        raise AttributeError(name)
    globals()[name]=pd.read_parquet(D/files[name])
    return globals()[name]
S=pd.read_csv(D/'schedule.csv',parse_dates=['signal_date','entry_date','exit_date'])
base=['market_equal','combo_50_50','current_2f','lowvol_only']
def weights(f):
    n=len(f)//4
    def top(key):
        return pd.Series(1/n,index=f.sort_values(key,ascending=False).symbol.head(n))
    lv=top('lowvol')
    out={'market_equal':pd.Series(1/len(f),index=f.symbol),'lowvol_only':lv,'current_2f':top('score_2f')}
    for name,key in [('combo_50_50','score_2f'),('no_rev','ma_ratio'),('no_ma','reversal')]:
        out[name]=.5*top(key).add(lv,fill_value=0)
    return out

def targets(factors,schedule,check=False):
    if check:
        archive=__getattr__('T')
    rows=[]
    for it in schedule.itertuples(index=False):
        f=factors[factors.signal_date==it.signal_date]
        assert f.lowvol.nunique()>1
        for k,w in weights(f).items():
            assert abs(w.sum()-1)<1e-10
            if check and k in base:
                old=archive[(archive.signal_date==it.signal_date)&(archive.scheme==k)].set_index('symbol').weight
                assert set(w.index)==set(old.index)
                np.testing.assert_allclose(w,old.reindex(w.index))
            rows.append(pd.DataFrame(dict(**it._asdict(),scheme=k,symbol=w.index,weight=w.values)))
    return pd.concat(rows,ignore_index=True)

def run(market,t,folder,archive=None):
    folder.mkdir(exist_ok=True)
    daily=[]
    summary=[]
    for period,sub in t.groupby(np.where(t.signal_date<'2025-10-01','dev','review')):
        for k,g in sub.groupby('scheme'):
            if archive is not None and period=='review' and k in base:
                d=archive[(archive.period=='followup')&(archive.scheme==k)&(archive.policy=='delta')&(archive.cost_bps==25)].copy()
            else:
                d=simulate(market,g,'delta',25)[0]
            assert d.date.is_monotonic_increasing and d.date.nunique()==len(d)
            summary.append(dict(period=period,scheme=k,**metrics(d)))
            daily.append(d[['date','return','nav','fee_fraction','blocked_orders','stale_held_quotes']].assign(period=period,scheme=k))
    d=pd.concat(daily,ignore_index=True)
    d.to_csv(folder/'daily.csv',index=False)
    q=(1+d.pivot(index='date',columns='scheme',values='return')).groupby(lambda x:x.to_period('Q')).prod()-1
    q.to_csv(folder/'quarter.csv')
    a=pd.DataFrame(summary)
    a.to_csv(folder/'summary.csv',index=False)
    print(a[['period','scheme','annual_return_quarter_span','daily_sharpe','annual_volatility','daily_max_drawdown','annual_traded_notional']].round(5).to_string(index=False))
    print((q.iloc[:-4].lt(q.combo_50_50.iloc[:-4],axis=0)).sum())
if __name__=='__main__':
    F,P=__getattr__('F'),__getattr__('P')
    audit=[]
    for dt,f in F.groupby('signal_date'):
        counts=P[P.date<=dt].groupby('symbol').close.count().reindex(f.symbol)
        lv=weights(f)['lowvol_only']
        audit.append([dt,len(f),sum(counts>=61),f.lowvol.nunique(),sum(counts.loc[lv.index]<61),f.reversal.corr(f.ma_ratio)])
    a=pd.DataFrame(audit,columns=['signal','stocks','ready','distinct','unready_selected','corr'])
    a.to_csv(O/'coverage.csv',index=False)
    assert a.iloc[0].ready==0 and a.iloc[1:].unready_selected.sum()==0
    print(a.iloc[1:22].mean(numeric_only=True))
    run(Market(P),targets(F,S.iloc[1:],True),O,pd.read_parquet(D/'daily_portfolios.parquet'))
