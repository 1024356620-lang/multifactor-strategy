"""Offline checks of aggregate CSI500 portfolio returns. No third-party packages."""
import csv
import math
from pathlib import Path
from statistics import mean,stdev
import sys

ROOT=Path(__file__).resolve().parents[1]/'results'
OUT=ROOT/'release'
NAMES=['market_equal','combo_rebuild','combo_50_50','lowvol_only','lv_low_turn']

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def export():
    OUT.mkdir(exist_ok=True)
    books={k:{} for k in NAMES}
    summaries=[]
    for source in ('dynamic','liquidity'):
        for row in read(ROOT/source/'daily.csv'):
            k=row['scheme']
            if k in books and row['period'] in ('dev','review'):
                key=(row['period'],row['date'])
                assert key not in books[k]
                books[k][key]=row
        for r in read(ROOT/source/'summary.csv'):
            if r['period'] in ('dev','review') and r['scheme'] in books:
                summaries.append({k:r[k] for k in ('period','scheme','quarters','total_return',
                    'annual_return_quarter_span','daily_sharpe','daily_max_drawdown','annual_traded_notional')})
    keys=sorted(books[NAMES[0]])
    assert all(sorted(b)==keys for b in books.values())
    rows=[]
    for p,day in keys:
        row=dict(period=p,date=day)
        for k in NAMES:
            rec=books[k][p,day]
            row[k]=format(float(rec['return']),'.12g')
            row[k+'_trade']=format(float(rec['traded_fraction']),'.12g')
        rows.append(row)
    write(OUT/'daily.csv',rows)
    write(OUT/'summary.csv',summaries)

def verify():
    rows=read(OUT/'daily.csv')
    summary=read(OUT/'summary.csv')
    assert len(rows)==1519 and len(summary)==10
    assert [r['date'] for r in rows]==sorted(set(r['date'] for r in rows))
    for p,n,days in [('dev',21,1278),('review',4,241)]:
        block=[row for row in rows if row['period']==p]
        assert len(block)==days and all((row['date']<'2025-10-01')==(p=='dev') for row in block)
        assert len({(r['date'][:4],(int(r['date'][5:7])-1)//3) for r in block})==n
        records={r['scheme']:r for r in summary if r['period']==p}
        assert set(records)==set(NAMES)
        for k in NAMES:
            returns=[float(r[k]) for r in block]
            nav=peak=1.
            dd=0.
            for v in returns:
                assert math.isfinite(v) and v>-1
                nav*=1+v
                peak=max(peak,nav)
                dd=min(dd,nav/peak-1)
            annual=nav**(4/n)-1
            sharpe=mean(returns)/stdev(returns)*math.sqrt(252)
            turnover=sum(float(r[k+'_trade']) for r in block)*4/n
            for field,v in dict(quarters=n,total_return=nav-1,annual_return_quarter_span=annual,
                                daily_sharpe=sharpe,daily_max_drawdown=dd,annual_traded_notional=turnover).items():
                assert abs(v-float(records[k][field]))<1e-8,(p,k,field)
            print(p,k,f'annual={annual:.2%} SR={sharpe:.3f} DD={-dd:.2%} traded={turnover:.3f}')
        active=[float(r['lv_low_turn'])-float(r['market_equal']) for r in block]
        ir=mean(active)*math.sqrt(252)/stdev(active)
        assert round(ir,2)==(.30 if p=='dev' else -.08)
        print(p,'dual factor vs equal weight IR',round(ir,3))
    print('PASS: aggregate returns and turnover, 1519 days, 10 paths')

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    if sys.argv[1:]==['--export']:export()
    verify()
