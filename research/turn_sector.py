"""Post-hoc diagnostic, locked sector counts. No new scoring parameters."""
import sys
def offline(event,args):
    if event.startswith('socket.'):raise PermissionError('offline')
sys.addaudithook(offline)
from pathlib import Path
from types import SimpleNamespace
import zipfile,io,numpy as np,pandas as pd
sys.path.append(str(Path(__file__).resolve().parent))
from pit_engine import simulate,metrics
root=Path(__file__).resolve().parents[1]
d=root/'results/dynamic'
l=d.parent/'liquidity'
f=pd.read_parquet(d/'factors.parquet')
lv=pd.read_parquet(d/'targets.parquet').query("scheme=='lowvol_only'")
mix=pd.read_parquet(l/'targets.parquet').query("scheme=='lv_low_turn'")
def rank(x):return ((x.rank()-.5)/x.count()-.5).fillna(0)
targets=[]
for q,b in lv.groupby('quarter'):
    if q<'2020Q3':continue
    g=f[f.quarter==q].set_index('symbol').sort_index()
    assert g.sector.notna().all()
    count=g.loc[b.symbol,'sector'].value_counts()
    score=(rank(g.lowvol)-rank(g.turnover_ratio))/2
    ranked=score.sort_values(ascending=False,kind='stable')
    assert set(ranked.index[:len(b)])==set(mix[mix.quarter==q].symbol)
    sectors=g.loc[ranked.index,'sector']
    chosen=sectors[sectors.groupby(sectors).cumcount()<sectors.map(count).fillna(0)]
    assert chosen.value_counts().to_dict()==count.to_dict()
    targets.append(b.assign(symbol=chosen.index.to_numpy(),scheme='locked_turn',
                            changed=len(set(chosen.index)-set(b.symbol))))
t=pd.concat(targets,ignore_index=True)
assert len(t)==3124
t.to_csv(l/'locked_targets.csv',index=False)
with zipfile.ZipFile(root/'data/PIT500_v2.zip') as z:
    chunks=[dict(np.load(io.BytesIO(z.read(k)),allow_pickle=False))
            for k in sorted(z.namelist()) if k.endswith('.npz')]
codes=np.concatenate([a['codes'] for a in chunks]).tolist()
dates=pd.to_datetime(chunks[0]['days'].astype(str))
data={k:np.hstack([a[k] for a in chunks]) for k in ['open','close','high','low','volume','money','paused']}
data['amount']=data.pop('money')
data['volume'][data['paused']==1]=0
ix={s:i for i,s in enumerate(codes)}
for old,new,date,raw,ratio in [('300114.XSHE','302132.XSHE','2025-02-17',72.18,1.),('600068.XSHG','601868.XSHG','2021-09-28',9.93,4.4337)]:
    i=dates.get_loc(date)
    x=data['close'][:i,ix[old]]
    scale=raw/(ratio*x[x>0][-1])
    for k,v in data.items():
        v[:i,ix[new]]=v[:i,ix[old]]*(scale if k in ('open','close','high','low') else 1)
m=SimpleNamespace(codes=codes,dates=dates,lookup=ix,data=data,
    close_marks=pd.DataFrame(data['close']).where(lambda a:a>0).ffill().values,
    writeoffs={pd.Timestamp('2023-06-30'):['000540.XSHE']})
base=pd.read_csv(d/'quarter.csv',index_col=0).lowvol_only
stats=[]
daily=[]
quarters=[]
for period,sub in [('dev',t[t.quarter<'2025Q4']),('review',t[t.quarter>='2025Q4'])]:
    a,tr,_=simulate(m,sub,'delta',25)
    np.testing.assert_allclose(a.nav,a.cash+a.positions_value,atol=1e-10)
    np.testing.assert_allclose(np.diff(np.r_[1,a.nav]),a.overnight_pnl+a.intraday_pnl-a.fee,atol=1e-10)
    np.testing.assert_allclose(a.fee,.0025*a.traded_notional,atol=1e-10)
    assert a.cash.min()>-1e-9
    q=(1+a['return']).groupby(a.date.dt.to_period('Q')).prod()-1
    q.index=q.index.astype(str)
    diff=q-base.loc[q.index]
    assert len(q)==(21 if period=='dev' else 4) and diff.notna().all()
    lo=hi=np.nan
    if period=='dev':
        starts=np.random.default_rng(20261219).integers(21,size=(10000,6,1))
        idx=((starts+np.arange(4))%21).reshape(10000,24)[:,:21]
        lo,hi=np.quantile(diff.values[idx].mean(axis=1),[.025,.975])
    stats.append(dict(period=period,**metrics(a),delta=diff.mean(),wins=(diff>0).sum(),
                      lo=lo,hi=hi,changed=sub.groupby('quarter').changed.first().mean()))
    daily.append(a.assign(period=period))
    quarters.append(pd.DataFrame(dict(net=q,vs_lv=diff)))
pd.concat(daily).to_csv(l/'locked_daily.csv',index=False)
pd.concat(quarters).to_csv(l/'locked_quarters.csv',index_label='quarter')
out=pd.DataFrame(stats)
out.to_csv(l/'locked_summary.csv',index=False)
print(out.round(6).to_string(index=False))
