"""Cross-sectional partial rank IC, nonoverlapping quarters. Research labels only."""
import pandas as pd
import numpy as np

def residual(y,x):
    return y-x@np.linalg.lstsq(x,y,rcond=None)[0]

def study(factors,prices,schedule,folder):
    names=['reversal','ma_ratio','lowvol']
    rows=[]
    bydate=prices.set_index(['date','symbol']).sort_index()
    for i,it in enumerate(schedule.itertuples()):
        f=factors[factors.signal_date==it.signal_date].set_index('symbol')
        hist=prices[prices.date<=it.signal_date].sort_values('date').groupby('symbol')
        amount=hist.tail(20).groupby('symbol').amount.mean()
        f=f.assign(amount=amount,ready=hist.close.count())
        start=bydate.loc[it.entry_date]
        last=i==len(schedule)-1 or schedule.iloc[i+1].signal_date.year==2025 and schedule.iloc[i+1].quarter=='2025Q4'
        end=bydate.loc[it.exit_date if last else schedule.iloc[i+1].entry_date]
        y=end['close' if last else 'open']/start.open-1
        valid=(start.volume>0)&(end.volume>0)&(start.open>0)&np.isfinite(y)
        data=f.assign(y=y[valid]).query('ready>=61')[names+['amount','avg_turn','y']].dropna().rank(pct=True)
        for k in names:
            for mode in ['other_signals','plus_liquidity']:
                controls=[v for v in names if v!=k]
                if mode=='plus_liquidity':
                    controls+=['avg_turn','amount']
                x=np.column_stack([np.ones(len(data)),data[controls]])
                a,b=data[k].values,data.y.values
                ra,rb=residual(a,x),residual(b,x)
                assert abs(x.T@ra).max()<1e-7
                rows.append(dict(period='dev' if it.quarter<'2025Q4' else 'review',quarter=it.quarter,
                    factor=k,mode=mode,pool=len(f),n=len(data),raw=np.corrcoef(a,b)[0,1],
                    partial=np.corrcoef(ra,rb)[0,1],remaining_variance=ra.var()/a.var()))
    a=pd.DataFrame(rows)
    a.to_csv(folder/'ic_quarter.csv',index=False)
    out=[]
    for key,g in a.groupby(['period','factor','mode']):
        z=g.partial.to_numpy()
        # Contiguous four-quarter circular blocks. Small sample diagnostic only.
        ci=[np.nan,np.nan]
        if len(z)>=12:
            idx=np.random.default_rng(20261219).integers(len(z),size=(10000,(len(z)+3)//4,1))
            ix=((idx+np.arange(4))%len(z)).reshape(10000,-1)[:,:len(z)]
            ci=np.quantile(z[ix].mean(1),[.025,.975])
        out.append([*key,len(z),g.raw.mean(),z.mean(),sum(z>0),*ci,g.remaining_variance.mean(),g.n.sum()/g.pool.sum()])
    r=pd.DataFrame(out,columns=['period','factor','mode','quarters','raw','partial','positive','lo','hi','remaining','coverage'])
    r.to_csv(folder/'ic.csv',index=False)
    print(r.round(5).to_string(index=False))
if __name__=='__main__':
    from ablation import F,P,S,O
    study(F,P,S.iloc[1:],O)
