"""Joint circular block bootstrap, within predeclared families, no refitting."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

def review(x, family):
    assert len(x)==25 and x.notna().all().all()
    dev=x.loc[:'2025Q3']
    later=x.loc['2025Q4':]
    assert len(dev)==21 and len(later)==4
    n=len(dev)
    start=np.random.default_rng(20261219).integers(n,size=(10000,(n+3)//4,1))
    idx=((start+np.arange(4))%n).reshape(len(start),-1)[:,:n]
    # Use the same quarters for every contrast, preserving cross-model dependence.
    err=dev.to_numpy()[idx].mean(axis=1)-dev.mean().to_numpy()
    se=err.std(axis=0,ddof=1)
    assert (se>0).all()
    band=np.quantile(np.max(np.abs(err/se),axis=1),.95)*se
    return pd.DataFrame(dict(family=family,dev_mean=dev.mean(),sim_lo=dev.mean()-band,
                             sim_hi=dev.mean()+band,dev_wins=(dev>0).sum(),
                             review_mean=later.mean(),review_wins=(later>0).sum()))

def main(mode):
    assert mode in ('liquidity','fundamental')
    path=Path(__file__).resolve().parents[1]/'results'/mode
    q=pd.read_csv(path/'paired.csv').pivot(index='quarter',columns='scheme',values='net')
    lv=pd.read_csv(path.parent/'dynamic/quarter.csv',index_col=0).lowvol_only.loc[q.index]
    ic=pd.read_csv(path/'ic.csv').pivot(index='quarter',columns='factor',values='partial')
    rows=[review(ic,'partial_rank_ic'),review(q.filter(regex='^lv_').sub(lv,axis=0),'added_to_lv')]
    if mode=='fundamental':
        contrasts=q.filter(regex='^omit_').rsub(q.four,axis=0)
        contrasts['vs_lowvol']=q.four-lv
        rows.append(review(contrasts,'four_minus'))
    result=pd.concat(rows)
    result.to_csv(path/'joint.csv',index_label='contrast')
    print(result.round(5).to_string())

if __name__=='__main__':
    main(sys.argv[1])
