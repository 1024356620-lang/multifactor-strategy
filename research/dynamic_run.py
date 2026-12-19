"""PIT CSI500: no refitting, pooled exit marks, quarter-open membership."""
from jq_market import read,out,root,S
from ablation import targets
from pit_engine import simulate,metrics
from risk_review import risk
import numpy as np
import pandas as pd
from zipfile import ZipFile

def prepare():
    m,p,a=read()
    with ZipFile(root/'data/STYLE500.zip') as z:
        v=pd.read_csv(z.open('style.csv'),parse_dates=['day']).rename(columns={'day':'date'})
    u=p.merge(v,how='left',validate='one_to_one')
    assert len(u)==13000 and u.market_cap.notna().all()
    # Keep instrument keys constant across corporate actions, in successor price units.
    # Rebase *prior* quotes by a constant, preserving pre-event returns.
    for old,new,date,last_raw,ratio in [('300114.XSHE','302132.XSHE','2025-02-17',72.18,1.),
                                          ('600068.XSHG','601868.XSHG','2021-09-28',9.93,4.4337)]:
        j,k=m.lookup[old],m.lookup[new]
        i=m.dates.get_loc(date)
        assert not np.any(m.data['close'][i:,j]>0) and not np.any(m.data['close'][:i,k]>0)
        prior=m.close_marks[i-1,j]
        scale=last_raw/(ratio*prior)
        for name,x in m.data.items():
            x[:i,k]=x[:i,j]*(scale if name in ('open','close','high','low') else 1)
        u.loc[u.code==old,'code']=new
    assert not u.duplicated(['date','code']).any()
    m.close_marks=pd.DataFrame(m.data['close']).where(lambda x:x>0).ffill().values
    m.writeoffs={pd.Timestamp('2023-06-30'):['000540.XSHE']}
    assert not (m.data['close'][m.dates>='2023-06-30',m.lookup['000540.XSHE']]>0).any()
    def rank(x):
        med=x.median()
        b=3*(x-med).abs().median()
        return (x.clip(med-b,med+b) if b else x).rank(pct=True)-.5
    factors=[]
    for t in S.itertuples():
        day=t.signal_date
        v=u[u.date==day].sort_values('code').set_index('code')
        ix=[m.lookup[k] for k in v.index]
        i=m.dates.get_loc(day)
        c=pd.DataFrame(m.data['close'][i-60:i+1,ix],columns=v.index)
        # Gezhouba returns are not China Energy Engineering signal history.
        if day<pd.Timestamp('2021-09-28')+pd.Timedelta(days=90) and day>=pd.Timestamp('2021-09-28'):
            c.loc[m.dates[i-60:i+1]<pd.Timestamp('2021-09-28'),'601868.XSHG']=np.nan
        ok=(c.tail(21)>0).all()
        c=c.loc[:,ok]
        f=v.loc[c.columns].copy()
        f['reversal']=rank(1-c.iloc[-1]/c.iloc[-21])
        f['ma_ratio']=-rank(c.tail(5).mean()/c.tail(20).mean()-1)
        f['lowvol']=.5-c.pct_change(fill_method=None).iloc[1:].std(skipna=False).fillna(99.).rank(pct=True)
        f['score_2f']=(f.reversal+f.ma_ratio)/2
        f['amount']=pd.DataFrame(m.data['amount'][i-19:i+1,ix],columns=v.index).mean()
        f['symbol']=f.index
        f['signal_date']=day
        f['quarter']=t.quarter
        factors.append(f)
    F=pd.concat(factors,ignore_index=True)
    n=F.groupby('quarter').size()
    assert n.sum()==12999 and n.loc['2021Q4']==499
    a['eligible']=a.quarter.map(n)
    a.to_csv(out/'coverage.csv',index=False)
    return m,F

def study():
    m,f=prepare()
    t=targets(f,S)
    f.to_parquet(out/'factors.parquet',index=False)
    t.to_parquet(out/'targets.parquet',index=False)
    daily=[];summary=[];trades=[]
    for period,start,end in [('dev','2020Q3','2025Q3'),('review','2025Q4','2026Q3'),('warmup','2020Q2','2020Q2')]:
        group=t[t.quarter.between(start,end)]
        for k,g in group.groupby('scheme'):
            for policy in (['delta','full_rebuild'] if k=='combo_50_50' and period!='warmup' else ['delta']):
                name=k if policy=='delta' else 'combo_rebuild'
                d,b,_=simulate(m,g,policy,25)
                assert d.cash.min()>-1e-9
                print(period,name,d.held_stocks.iloc[-1],d.positions_value.iloc[-1],flush=True)
                # Independently reconstruct raw cash and marked equity from signed trades.
                flow=b.assign(flow=-b.quantity_change*b.price-b.fee).groupby('date').flow.sum()
                cash=1+flow.reindex(d.date,fill_value=0).cumsum()
                pos=b.pivot_table(index='date',columns='symbol',values='quantity_change',aggfunc='sum').reindex(index=d.date,columns=m.codes).fillna(0).cumsum()
                pos.loc[pos.index>=pd.Timestamp('2023-06-30'),'000540.XSHE']=0.
                if d.held_stocks.iloc[-1]:print(pos.iloc[-1][pos.iloc[-1]>1e-12])
                val=np.nansum(pos.values*m.close_marks[m.dates.get_indexer(d.date)],axis=1)
                err=np.max(abs(cash.values+val-d.nav.values))
                assert err<1e-8 and pos.values.min()>-1e-9
                summary.append(dict(period=period,scheme=name,error=err,**metrics(d)))
                daily.append(d.assign(period=period,scheme=name))
                trades.append(b.assign(period=period,scheme=name))
    a=pd.DataFrame(summary)
    a.to_csv(out/'summary.csv',index=False)
    d=pd.concat(daily,ignore_index=True)
    d.to_csv(out/'daily.csv',index=False)
    pd.concat(trades,ignore_index=True).to_parquet(out/'trades.parquet',index=False)
    q=(1+d.pivot(index='date',columns='scheme',values='return')).groupby(lambda x:x.to_period('Q')).prod(min_count=1)-1
    q.to_csv(out/'quarter.csv')
    print(a[['period','scheme','annual_return_quarter_span','daily_sharpe','daily_max_drawdown','annual_traded_notional','error']].to_string(index=False))
    risk(out)
if __name__=='__main__':
    study()

