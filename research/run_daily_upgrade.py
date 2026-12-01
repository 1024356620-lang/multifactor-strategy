import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from daily_engine import Market,simulate,metrics,POLICIES
from signals import ROOT,SCHEMES

def main():
    out=ROOT/'results/daily_upgrade';targets=pd.read_parquet(out/'targets.parquet');prices=pd.read_parquet(out/'prices_local.parquet')
    market=Market(prices);protocol=json.loads((ROOT/'research/protocol.json').read_text())
    rows=[];navs=[];quarters=[]
    for period,(start,end) in protocol['periods'].items():
        subset=targets[targets.signal_date.between(start,end)]
        for scheme in SCHEMES:
            signal=subset[subset.scheme.eq(scheme)]
            for policy in POLICIES:
                costs=[25] if policy in ['legacy_credit','funded_price_only'] else [0,10,25,50]
                for bps in costs:
                    d,tr,h=simulate(market,signal,policy,bps,keep_holdings=bps==25)
                    key={'period':period,'scheme':scheme,'policy':policy,'cost_bps':bps}
                    row=metrics(d);row.update(key);rows.append(row);navs.append(d.assign(**key))
                    q=d.groupby(d.date.dt.to_period('Q')).nav.last();qr=q/q.shift(1,fill_value=1)-1
                    for quarter,value in qr.items():quarters.append({**key,'quarter':str(quarter),'net_return':value})
                    if bps==25:
                        folder=out/'ledgers'/period/scheme/policy;folder.mkdir(parents=True,exist_ok=True)
                        d.to_csv(folder/'daily.csv',index=False);tr.to_csv(folder/'trades.csv',index=False);h.to_parquet(folder/'holdings.parquet',index=False)
                print('COMPLETE',period,scheme,policy,flush=True)
    nav=pd.concat(navs,ignore_index=True);nav.to_parquet(out/'daily_portfolios.parquet',index=False);nav.to_csv(out/'daily_portfolios.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False);q=pd.DataFrame(quarters);q.to_csv(out/'quarterly_returns.csv',index=False)
    recon=pd.read_csv(out/'original_reconstructed.csv',parse_dates=['signal_date']);recon['quarter']=recon.signal_date.dt.to_period('Q').astype(str)
    original=q[q.policy.eq('legacy_credit')].merge(recon,on=['scheme','quarter'],validate='one_to_one')
    original['error']=original.net_return-original.net_pnl
    np.testing.assert_allclose(original.net_return,original.net_pnl,atol=1e-10)
    original.to_csv(out/'daily_to_original_reconciliation.csv',index=False)
    # Same rebalance times and zero fees: isolate whether fills/allocation rules change exposure.
    equiv=[]
    for (period,scheme),g in nav[nav.cost_bps.eq(0)&nav.policy.isin(['full_rebuild','delta'])].groupby(['period','scheme']):
        p=g.pivot(index='date',columns='policy',values='nav')
        equiv.append({'period':period,'scheme':scheme,'max_nav_difference_zero_cost':float((p.full_rebuild-p.delta).abs().max()),'terminal_difference_zero_cost':float(p.delta.iloc[-1]-p.full_rebuild.iloc[-1])})
    pd.DataFrame(equiv).to_csv(out/'zero_cost_execution_comparison.csv',index=False)
    bridges=[];s=pd.DataFrame(rows)
    for (period,scheme),g in s[s.cost_bps.eq(25)].groupby(['period','scheme']):
        g=g.set_index('policy')
        for a,b,label in [('funded_price_only','legacy_credit','cash_funding'),('quarter_exit','funded_price_only','execution_proxy'),('full_rebuild','quarter_exit','boundary_holding_and_execution_timing'),('delta','full_rebuild','netting_same_rebalance_dates')]:
            bridges.append({'period':period,'scheme':scheme,'change':label,'from_policy':b,'to_policy':a,
              'total_return_difference':float(g.loc[a,'total_return']-g.loc[b,'total_return']),
              'annual_return_difference':float(g.loc[a,'annual_return_quarter_span']-g.loc[b,'annual_return_quarter_span']),
              'annual_traded_notional_difference':float(g.loc[a,'annual_traded_notional']-g.loc[b,'annual_traded_notional'])})
    pd.DataFrame(bridges).to_csv(out/'change_attribution.csv',index=False)
    manifest={'protocol':protocol,'numpy':np.__version__,'pandas':pd.__version__,'source_snapshot':json.loads((ROOT/'research/source_snapshot.json').read_text()),
       'code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'research').glob('*.py')},
       'series':len(rows),'legacy_quarters_reconciled':len(original),'max_original_daily_reconstruction_error':float(original.error.abs().max())}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('ALL COMPLETE',len(rows),'series; original quarter max error',original.error.abs().max(),flush=True)

if __name__=='__main__':main()
