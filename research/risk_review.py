"""Arithmetic active return decomposition, within pool. Not CAPM alpha."""
import pandas as pd
import numpy as np
from pathlib import Path

def risk(folder):
    raw=pd.read_csv(folder/'daily.csv')
    result=[]
    for period,g in raw.groupby('period'):
        r=g.pivot(index='date',columns='scheme',values='return')
        fees=g.pivot(index='date',columns='scheme',values='fee_fraction')
        gross=r+fees
        b=gross.market_equal
        for k in r:
            beta=gross[k].cov(b)/b.var()
            active=r[k]-r.market_equal
            exposure=(beta-1)*b
            residual=gross[k]-beta*b
            cost=fees.market_equal-fees[k]
            np.testing.assert_allclose(active,exposure+residual+cost,atol=1e-12)
            result.append(dict(period=period,scheme=k,beta=beta,market_var_share=beta**2*b.var()/gross[k].var(),
                exposure=252*exposure.mean(),residual=252*residual.mean(),cost=252*cost.mean(),
                active=252*active.mean(),tracking_error=active.std()*np.sqrt(252)))
    a=pd.DataFrame(result)
    a.to_csv(folder/'risk.csv',index=False)
    print(a.round(5).to_string(index=False))
if __name__=='__main__':
    risk(Path(__file__).resolve().parents[1]/'results/review')
