from jqdata import *
import pandas as pd, numpy as np
cal500=pd.DatetimeIndex(get_trade_days(start_date='2020-04-01',end_date='2026-09-30'))
qs500=[g for _,g in pd.Series(cal500).groupby(cal500.to_period('Q'))]
u500=[sorted(get_index_stocks('000905.XSHG',date=g.iloc[0].date())) for g in qs500]
print('POOL_OK',len(qs500),[len(set(c)) for c in u500],len(set.union(*map(set,u500))))
print(get_price(u500[0][:2],end_date='2020-04-01',count=2,fields=['open','close','volume','money','high','low','paused'],fq='post',panel=False))
import os,zipfile,gc
from IPython.display import FileLink,display
def csi_collect():
    path='CSI500_PIT26_v2'
    os.makedirs(path,exist_ok=True)
    union=sorted(set.union(*map(set,u500)))
    days=pd.DatetimeIndex(get_trade_days(start_date='2019-12-01',end_date='2026-09-30'))
    files=[]
    for i in range(0,len(union),40):
        codes=union[i:i+40]
        fn=path+'/b%04d.npz'%i
        if not os.path.exists(fn):
            p=get_price(codes,start_date='2019-12-01',end_date='2026-09-30',frequency='daily',fields=['open','close','volume','money','high','low','paused'],fq='post',panel=False,skip_paused=False)
            p['time']=pd.to_datetime(p.time)
            assert not p.duplicated(['time','code']).any()
            a={k:p.pivot(index='time',columns='code',values=k).reindex(index=days,columns=codes).values.astype(float) for k in ['open','close','high','low','paused','volume','money']}
            np.savez_compressed(fn,codes=np.array(codes),days=days.strftime('%Y%m%d').astype(int).values,**a)
            del p,a
            gc.collect()
        files.append(fn)
        if i%200==0:print('BARS500',i,flush=True)
    with zipfile.ZipFile('PIT500_v2.zip','w') as z:
        for f in files:z.write(f,os.path.basename(f))
        z.writestr('members.csv','date,code\n'+''.join(str(g.iloc[0].date())+','+c+'\n' for g,codes in zip(qs500,u500) for c in codes))
        z.writestr('source.py',In[len(In)-1])
    print('READY500',os.path.getsize('PIT500_v2.zip'),flush=True)
    display(FileLink('PIT500_v2.zip'))
csi_collect()
def jq500_extra():
    for code,dt in [('300114.XSHE','2025-02-14'),('302132.XSHE','2025-02-17'),('600068.XSHG','2021-09-01'),('601868.XSHG','2021-09-28')]:
        print('ACTIONS500',code,get_price(code,end_date=dt,count=1,fields=['close','pre_close'],fq=None).values.tolist(),flush=True)
    li=[]
    for g,codes in zip(qs500,u500):
        day=g.iloc[0].date()
        ind=get_industry(codes,date=day)
        df=pd.DataFrame({'code':codes,'day':str(day),'sector':[(ind.get(c,{}) .get('sw_l1') or {}).get('industry_code') for c in codes]})
        v=get_fundamentals(query(valuation.code,valuation.market_cap,valuation.circulating_market_cap).filter(valuation.code.in_(codes)),date=day)
        tr=get_fundamentals_continuously(query(valuation.code,valuation.turnover_ratio).filter(valuation.code.in_(codes)),end_date=day,count=20,panel=False)
        df=df.merge(v,on='code',how='left').merge(tr.groupby('code').turnover_ratio.mean().reset_index(),on='code',how='left')
        li.append(df)
    with zipfile.ZipFile('STYLE500.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('style.csv',pd.concat(li).to_csv(index=False))
        z.writestr('extra.py',In[len(In)-1])
    print('STYLES500',len(li))
    display(FileLink('STYLE500.zip'))
jq500_extra()