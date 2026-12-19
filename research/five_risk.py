"""Independent saved-ledger checks and matched peak-to-trough diagnostics."""
from pathlib import Path
import csv, statistics, math
root=Path(__file__).resolve().parents[1]/'results'
dst=root/'five_groups'

def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def quarter(d):
    return d[:4]+'Q'+str((int(d[5:7])+2)//3)

def run():
    daily=read(dst/'daily.csv')
    baseline=read(root/'liquidity/daily.csv')
    stats=read(dst/'summary.csv')
    windows=[]; conditional=[]
    for period in ('dev','review'):
        q={r['quarter']:r for r in read(dst/'quarters.csv') if r['period']==period}
        paths={}
        for key in ('base','five','locked'):
            rows=[r for r in (baseline if key=='base' else daily) if r['period']==period and
                  r['scheme']==('lv_low_turn' if key=='base' else key)]
            info=next(r for r in stats if r['period']==period and r['scheme']==key)
            nav=1.; series={}; end={}
            for r in rows:
                assert abs(float(r['fee'])-.0025*float(r['traded_notional']))<1e-10
                nav+=float(r['overnight_pnl'])+float(r['intraday_pnl'])-float(r['fee'])
                assert abs(nav-float(r['nav']))<1e-10
                series[r['date']]=nav
                end[quarter(r['date'])]=nav
            assert len(series)==len(rows) and list(series)==sorted(series) and end.keys()==q.keys()
            last=1.
            for t,v in end.items():
                assert abs(v/last-1-float(q[t][key]))<1e-10
                last=v
            paths[key]=series
        assert list(paths['base'])==list(paths['five'])==list(paths['locked'])
        for key,s in paths.items():
            peak=1.;worst=0.;day=next(iter(s))
            for d,v in s.items():
                if v>=peak:
                    peak,day=v,d
                if v/peak-1<worst:
                    worst,start,stop=v/peak-1,day,d
            check=next(r for r in stats if r['period']==period and r['scheme']==key)
            assert abs(worst-float(check['daily_max_drawdown']))<1e-10
            windows.append(dict(period=period,reference=key,start=start,stop=stop,
                                **{k:p[stop]/p[start]-1 for k,p in paths.items()}))
        for negative in (True,False):
            group=[r for r in q.values() if (float(r['base'])<0)==negative]
            for k in ('five','locked'):
                delta=[float(r[k])-float(r['base']) for r in group]
                conditional.append(dict(period=period,negative=negative,scheme=k,n=len(delta),
                                        wins=sum(v>0 for v in delta),mean=statistics.mean(delta),
                                        median=statistics.median(delta)))
    save(dst/'drawdowns.csv',windows)
    save(dst/'conditional.csv',conditional)

if __name__=='__main__':
    run()
