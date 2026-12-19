"""Reconcile archived and new ledgers independently, without simulation imports."""
import csv
from pathlib import Path
from collections import defaultdict
from statistics import mean,stdev
from math import prod,sqrt

folder=Path(__file__).resolve().parents[1]/'results'/'construction'
def read(name):
    with (folder/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def check(x,y):
    assert abs(x-float(y))<1e-9,(x,y)

def ledger(rows):
    series={}
    nav=peak=1.
    drawdown=0.
    for r in rows:
        before=nav
        fee=float(r['fee'])
        check(fee,.0025*float(r['traded_notional']))
        gross=float(r['overnight_pnl'])+float(r['intraday_pnl'])
        nav+=gross-fee
        check(nav,r['nav'])
        check(nav,float(r['cash'])+float(r['positions_value']))
        check(nav/before-1,r['return'])
        peak=max(peak,nav)
        drawdown=min(drawdown,nav/peak-1)
        series[r['date']]=((gross-fee)/before,gross/before,-fee/before)
    assert len(series)==len(rows) and list(series)==sorted(series)
    return series,drawdown

def run():
    targets=defaultdict(dict)
    for r in read('targets.csv'):
        assert r['signal_date']<r['entry_date']<=r['exit_date']
        g=targets[r['quarter'],r['scheme']]
        assert r['symbol'] not in g
        g[r['symbol']]=float(r['weight'])
    assert len(targets)==125
    for (q,k),g in targets.items():
        assert len(g)==(124 if q=='2021Q4' else 125)
        assert 0<min(g.values()) and max(g.values())<=2/len(g)+1e-10
        check(sum(g.values()),1.)
    new=read('daily.csv')
    old=[r for r in read('../liquidity/daily.csv') if r['scheme']=='lv_low_turn']
    pool=[r for r in read('../dynamic/daily.csv') if r['scheme']=='market_equal']
    output=[]
    for p in ['dev','review']:
        qs={r['quarter']:r for r in read('quarters.csv') if r['period']==p}
        base,_=ledger([r for r in old if r['period']==p])
        ref,_=ledger([r for r in pool if r['period']==p])
        for info in read('summary.csv'):
            if info['period']!=p:continue
            k=info['scheme']
            rows=[r for r in (old if k=='base' else new) if r['period']==p and (k=='base' or r['scheme']==k)]
            x,dd=ledger(rows)
            assert x.keys()==base.keys()==ref.keys()
            check(dd,info['daily_max_drawdown'])
            active=[x[d][0]-ref[d][0] for d in x]
            check(stdev(active)*sqrt(252),info['tracking'])
            check(mean(active)*sqrt(252)/stdev(active),info['IR'])
            ret=[v[0] for v in x.values()]
            check(prod(1+r for r in ret)**(4/len(qs))-1,info['annual_return_quarter_span'])
            check(mean(ret)*sqrt(252)/stdev(ret),info['daily_sharpe'])
            changes=[]
            for q,r in qs.items():
                dates=[d for d in x if d[:4]+'Q'+str((int(d[5:7])+2)//3)==q]
                check(prod(1+x[d][0] for d in dates)-1,r[k])
                changes.append(float(r[k])-float(r['base']))
            if k=='base':continue
            check(mean(changes),info['mean_delta'])
            gross,fee,net=[252*10000*mean(x[d][i]-base[d][i] for d in x) for i in (1,2,0)]
            check(gross+fee,net)
            output.append(dict(period=p,scheme=k,gross_bp=gross,fee_saved_bp=fee,net_bp=net,
                               sum_traded_fraction=sum(float(r['traded_fraction']) for r in rows)))
    with (folder/'cost_bridge.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=output[0])
        w.writeheader()
        w.writerows(output)
    print(len(targets),'target sets;',len(new),'new rows verified')

if __name__=='__main__':
    run()
