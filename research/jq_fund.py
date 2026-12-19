"""JoinQuant research cell. Only point-in-time public reports and valuations."""
from jqdata import *
import pandas as pd,zipfile
from IPython.display import FileLink,display

def fund500_v1():
    dates=pd.DatetimeIndex(get_trade_days(start_date='2020-07-01',end_date='2026-09-30'))
    groups=[g for _,g in pd.Series(dates).groupby(dates.to_period('Q'))]
    rows=[]
    for g in groups:
        t=g.iloc[0].date()
        asof=get_trade_days(end_date=t,count=2)[0]
        codes=sorted(get_index_stocks('000905.XSHG',date=t))
        d=pd.DataFrame({'code':codes,'date':str(t),'asof':str(asof)})
        for table,fields,tag in [(valuation,[valuation.pe_ratio,valuation.pb_ratio],'v'),(indicator,[indicator.pubDate,indicator.statDate,indicator.roe,indicator.inc_revenue_year_on_year,indicator.inc_net_profit_year_on_year],'i'),(balance,[balance.pubDate,balance.statDate,balance.total_assets,balance.total_liability],'b')]:
            r=get_fundamentals(query(table.code,*fields).filter(table.code.in_(codes)),date=asof)
            assert r.code.is_unique
            r=r.rename(columns={k:tag+'_'+k for k in r.columns if k!='code'})
            d=d.merge(r,on='code',how='left')
        rows.append(d)
        if len(rows)%5==0:print('FUNDSTEP',len(rows),flush=True)
    a=pd.concat(rows,ignore_index=True)
    print('FUNDDONE',a.shape,a.isnull().sum().to_dict())
    with zipfile.ZipFile('PITFUND500.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('fund.csv',a.to_csv(index=False))
        z.writestr('jq_fund.py',In[len(In)-1])
    display(FileLink('PITFUND500.zip'))
fund500_v1()
