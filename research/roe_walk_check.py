"""Check date embargo, positions and net returns independently of the engine."""
from pathlib import Path
import csv,statistics
from math import isclose

out=Path(__file__).resolve().parents[1]/'results'/'roe_walk'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))

def run():
    targets=read('targets.csv')
    daily=read('daily.csv')
    quarters=read('quarters.csv')
    coef=read('coefficients.csv')
    schedule=read('../daily_upgrade/schedule.csv')
    dates=[r for r in schedule if r['quarter']>='2021Q3']
    assert len(coef)==42 and len(quarters)==14
    for row in coef:
        i=next(i for i,r in enumerate(dates) if r['quarter']==row['quarter'])
        assert int(row['train_n'])==i-1 and row['last_label']<row['signal']==dates[i]['signal_date']
        expected=dates[i-2]['exit_date'] if dates[i-2]['quarter']=='2025Q3' else dates[i-1]['entry_date']
        assert expected==row['last_label']
    for rec in read('summary.csv'):
        p,k=rec['period'],rec['scheme']
        nav=peak=1.; dd=0.;end={}
        for r in daily:
            if (r['period'],r['scheme'])!=(p,k):continue
            nav+=float(r['overnight_pnl'])+float(r['intraday_pnl'])-.0025*float(r['traded_notional'])
            assert abs(nav-float(r['nav']))<1e-9
            peak=max(peak,nav);dd=min(dd,nav/peak-1)
            end[r['date'][:4]+'Q'+str((int(r['date'][5:7])+2)//3)]=nav
        assert abs(dd-float(rec['daily_max_drawdown']))<1e-9
        assert abs(nav**(4/len(end))-1-float(rec['annual_return_quarter_span']))<1e-9
        prev=1
        for r in quarters:
            if r['period']==p:
                v=end[r['quarter']]
                assert abs(v/prev-1-float(r[k]))<1e-9
                prev=v
    diag=[]
    for r in quarters:
        q=r['quarter']
        t=[v for v in targets if v['quarter']==q]
        books={k:{v['symbol'] for v in t if v['scheme']==k} for k in ('linear','fixed','curve','interaction','base')}
        assert books['linear']==books['fixed'] and all(len(s)==125 for s in books.values())
        assert len(t)==625 and all(isclose(float(v['weight']),1/125) for v in t)
        c=next(v for v in coef if v['model']=='curve' and v['quarter']==q)
        diff=[float(z['curve'])-float(z['linear']) for z in quarters if z['period']==r['period'] and z!=r]
        diag.append(dict(quarter=q,period=r['period'],curve_peak=.5-float(c['s'])/(2*float(c['s2'])),
                         concave=float(c['s2'])<0,curve_changed=len(books['curve']-books['linear']),
                         interaction_changed=len(books['interaction']-books['curve']),
                         curve_bp=1e4*(float(r['curve'])-float(r['linear'])),drop_one_mean_bp=1e4*statistics.mean(diff)))
    with (out/'diagnostics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=diag[0])
        w.writeheader();w.writerows(diag)
    print(len(daily),len(targets),len(coef))
    for p in ('dev','review'):
        v=[a['drop_one_mean_bp'] for a in diag if a['period']==p]
        print(p,min(v),max(v))

if __name__=='__main__':run()
