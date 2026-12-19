from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np
import pandas as pd
from io import BytesIO
from ablation import D,S
root=D.parents[1]
out=D.parent/'dynamic'
out.mkdir(exist_ok=True)
def read():
    with ZipFile(root/'data/PIT500_v2.zip') as z:
        assert z.testzip() is None
        pools=pd.read_csv(z.open('members.csv'),parse_dates=['date'])
        chunks=[]
        for name in sorted(z.namelist()):
            if name.endswith('.npz'):
                with np.load(BytesIO(z.read(name)),allow_pickle=False) as ar:
                    chunks.append(dict(ar))
    codes=np.concatenate([d['codes'] for d in chunks]).tolist()
    assert sorted(set(codes))==codes==sorted(pools.code.unique())
    assert not pools.duplicated().any() and pools.groupby('date').size().eq(500).all()
    assert list(pools.date.unique())==list(S.signal_date)
    dates=pd.to_datetime(chunks[0]['days'].astype(str))
    assert all(np.array_equal(d['days'],chunks[0]['days']) for d in chunks)
    assert dates.is_monotonic_increasing and dates.is_unique
    data={k:np.hstack([d[k] for d in chunks]) for k in ['open','close','volume','money','high','low','paused']}
    data['amount']=data.pop('money')
    data['volume'][data['paused']==1]=0
    marks=pd.DataFrame(data['close']).where(lambda x:x>0).ffill().values
    m=SimpleNamespace(codes=codes,lookup={s:i for i,s in enumerate(codes)},dates=dates,data=data,close_marks=marks)
    rows=[]
    prev=set()
    for t in S.itertuples():
        i=dates.get_loc(t.signal_date)
        assert dates[i+1]==t.entry_date and dates[dates.to_period('Q')==t.quarter][-1]==t.exit_date
        u=set(pools.loc[pools.date==t.signal_date,'code'])
        ix=[m.lookup[c] for c in sorted(u)]
        c=data['close'][i-60:i+1,ix]
        rows.append([t.quarter,len(u),len(u-prev) if prev else 0,len(prev-u),sum((c>0).all(axis=0)),sum(data['paused'][i,ix]==1),sum(~(data['open'][i+1,ix]>0))])
        prev=u
    a=pd.DataFrame(rows,columns=['quarter','pool','added','removed','ready','paused','no_entry'])
    a.to_csv(out/'coverage.csv',index=False)
    return m,pools,a
if __name__=='__main__':
    m,p,a=read()
    print(m.dates[[0,-1]],len(m.codes))
    print(a.to_string(index=False))
    print('max abs returns',pd.DataFrame(m.data['close']).pct_change(fill_method=None).abs().max().nlargest(5))
    print(p[p.code.str.startswith(('300114','302132'))].tail())
