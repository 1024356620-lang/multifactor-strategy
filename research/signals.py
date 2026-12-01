"""Rebuild the original frozen signals without fetching or modifying source data."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from factor_calc import build_cross_section
from preprocess import preprocess_factors
from ledger import Ledger

SCHEMES=['market_equal','current_2f','lowvol_only','combo_50_50']

def intervals(dates,start='2020-04-01',end='2026-09-30'):
    dates=pd.DatetimeIndex(dates);dates=dates[(dates>=pd.Timestamp(start))&(dates<=pd.Timestamp(end))]
    rows=[]
    for quarter in dates.to_period('Q').unique():
        q=dates[dates.to_period('Q')==quarter]
        if len(q)>1:rows.append({'signal_date':q[0],'entry_date':q[1],'exit_date':q[-1],'quarter':str(quarter)})
    return pd.DataFrame(rows)

def lowvol(df,date):
    sub=df[df.date<=date].tail(61)
    if len(sub)<61:return 99.
    r=sub.close.pct_change().dropna()
    return float(r.std()*np.sqrt(252)) if len(r)>=60 else 99.

def build_targets(raw,schedule):
    targets=[];factors=[]
    for it in schedule.itertuples():
        f=build_cross_section(raw,it.signal_date)
        if f is None or len(f)<20:raise ValueError('Insufficient original universe')
        if 'EP' not in f:f['EP']=0.
        v={code:lowvol(df,it.signal_date) for code,df in raw.items()}
        f['lowvol']=f.symbol.map(v);f=preprocess_factors(f)
        f['lowvol']=-(f.symbol.map(v).fillna(99.).rank(pct=True)-.5)
        f['score_2f']=.5*f.reversal+.5*f.ma_ratio
        # Preserve original pandas sorting and source stock order, including ties.
        two=f.sort_values('score_2f',ascending=False);lv=f.sort_values('lowvol',ascending=False)
        n=max(1,int(len(f)*.25));a=two.head(n).symbol.tolist();b=lv.head(n).symbol.tolist()
        weights={'market_equal':dict.fromkeys(f.symbol,1/len(f)),'current_2f':dict.fromkeys(a,1/n),'lowvol_only':dict.fromkeys(b,1/n)}
        combo={}
        for code in a:combo[code]=combo.get(code,0)+.5/n
        for code in b:combo[code]=combo.get(code,0)+.5/n
        weights['combo_50_50']=combo
        factors.append(f.assign(signal_date=it.signal_date))
        for scheme,w in weights.items():
            assert np.isclose(sum(w.values()),1.)
            for code,weight in w.items():targets.append({'scheme':scheme,'signal_date':it.signal_date,'entry_date':it.entry_date,'exit_date':it.exit_date,'quarter':it.quarter,'symbol':code,'weight':weight})
    return pd.DataFrame(targets),pd.concat(factors,ignore_index=True)

def original_reconstruction(raw,targets):
    rows=[]
    for scheme,g in targets.groupby('scheme'):
        lg=Ledger(commission_rate=.0025)
        for sd,h in g.groupby('signal_date'):
            entry=h.entry_date.iloc[0];end=h.exit_date.iloc[0];pe={};px={};status={};rets={}
            for code in h.symbol:
                df=raw[code];e=df[df.date.eq(entry)];valid=df[df.date.between(entry,end)].close.dropna();valid=valid[valid>0]
                p0=e.open.iloc[0] if len(e) and pd.notna(e.open.iloc[0]) and e.open.iloc[0]>0 else np.nan
                p1=valid.iloc[-1] if len(valid) else np.nan
                pe[code]=p0;px[code]=p1
                status[code]='unfilled_suspended' if pd.isna(p0) else 'no_valuation' if pd.isna(p1) else 'filled'
                rets[code]=p1/p0-1 if status[code]=='filled' else np.nan
            lg.record_period(sd,entry,end,h.symbol.tolist(),[],dict(zip(h.symbol,h.weight)),pe,px,rets,status)
        r=lg.reconcile();r['scheme']=scheme;rows.append(r)
    return pd.concat(rows,ignore_index=True)

def prepare():
    out=ROOT/'results/daily_upgrade';out.mkdir(parents=True,exist_ok=True)
    raw=pd.read_pickle(ROOT/'data/klines.pkl')
    for code,df in raw.items():
        df['date']=pd.to_datetime(df.date)
        assert df.date.is_monotonic_increasing and not df.date.duplicated().any()
    dates=pd.DatetimeIndex(sorted(set().union(*(set(df.date) for df in raw.values()))))
    schedule=intervals(dates);targets,factors=build_targets(raw,schedule)
    targets.to_parquet(out/'targets.parquet',index=False);factors.to_parquet(out/'factor_snapshots.parquet',index=False);schedule.to_csv(out/'schedule.csv',index=False)
    recon=original_reconstruction(raw,targets);recon.to_csv(out/'original_reconstructed.csv',index=False)
    checks=[]
    for period,folder,schemes in [('development','experiments_dev',SCHEMES),('followup','experiments_frozen_2025Q4_2026Q3',['market_equal','lowvol_only','combo_50_50'])]:
        for scheme in schemes:
            old=pd.read_csv(ROOT/folder/f'{scheme}_recon.csv',parse_dates=['signal_date'])
            new=recon[recon.scheme.eq(scheme)].merge(old,on='signal_date',suffixes=('_new','_old'),validate='one_to_one')
            assert len(new)==len(old)
            for col in ['gross_pnl','total_cost','net_pnl','n_positions','n_unfilled']:
                error=float((new[col+'_new']-new[col+'_old']).abs().max())
                if error>1e-10:raise ValueError(f'Original result mismatch {period}/{scheme}/{col}: {error}')
                checks.append({'period':period,'scheme':scheme,'field':col,'max_abs_error':error,'quarters':len(old)})
    pd.DataFrame(checks).to_csv(out/'original_reconciliation.csv',index=False)
    prices=pd.concat([df.assign(symbol=code) for code,df in raw.items()],ignore_index=True)
    prices.to_parquet(out/'prices_local.parquet',index=False)
    audit={'stocks':len(raw),'rows':len(prices),'first_date':str(prices.date.min().date()),'last_date':str(prices.date.max().date()),
      'zero_volume_rows':int(prices.volume.fillna(0).le(0).sum()),'nonpositive_prices':int(prices[['open','close']].le(0).any(axis=1).sum()),
      'original_reconciliation_fields':len(checks),'source_sha256':hashlib.sha256((ROOT/'data/klines.pkl').read_bytes()).hexdigest(),
      'universe':'Original 300-stock static pool; no historical constituents added; survivorship bias unresolved'}
    (out/'data_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit),flush=True)

if __name__=='__main__':prepare()
