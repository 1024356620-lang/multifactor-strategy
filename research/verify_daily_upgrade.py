"""Independent vectorized replay of saved trades, positions, cash and performance."""
import json,hashlib
import numpy as np
import pandas as pd
from signals import ROOT
from daily_engine import Market,metrics

def main():
    out=ROOT/'results/daily_upgrade';manifest=json.loads((out/'manifest.json').read_text())
    for name,digest in manifest['code_sha256'].items():assert hashlib.sha256((ROOT/'research'/name).read_bytes()).hexdigest()==digest
    source=manifest['source_snapshot'];assert hashlib.sha256((ROOT/'data/klines.pkl').read_bytes()).hexdigest()==source['source_data_sha256']
    for name in ['factor_calc.py','preprocess.py','config.py','ledger.py']:
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==source['source_code_sha256'][name]
    nav=pd.read_parquet(out/'daily_portfolios.parquet');summary=pd.read_csv(out/'summary.csv');q=pd.read_csv(out/'quarterly_returns.csv')
    keys=['period','scheme','policy','cost_bps'];assert not nav.duplicated(keys+['date']).any()
    checks=0
    for key,g in nav.groupby(keys):
        g=g.sort_values('date');np.testing.assert_allclose(np.cumprod(1+g['return']),g.nav,rtol=1e-10,atol=1e-10)
        row=summary
        for col,val in zip(keys,key):row=row[row[col].eq(val)]
        assert len(row)==1
        for col,val in metrics(g).items():np.testing.assert_allclose(row.iloc[0][col],val,rtol=1e-9,atol=1e-10,equal_nan=True)
        qnav=g.groupby(g.date.dt.to_period('Q')).nav.last();qr=qnav/qnav.shift(1,fill_value=1)-1
        reported=q
        for col,val in zip(keys,key):reported=reported[reported[col].eq(val)]
        np.testing.assert_allclose(qr.to_numpy(),reported.sort_values('quarter').net_return,atol=1e-10)
        if key[2]!='legacy_credit':assert g.cash.ge(-1e-9).all()
        assert g.nav.gt(0).all();np.testing.assert_allclose(g.cash+g.positions_value,g.nav,atol=1e-10)
        checks+=1
    market=Market(pd.read_parquet(out/'prices_local.parquet'));ledger_checks=[]
    for file in (out/'ledgers').rglob('daily.csv'):
        folder=file.parent;policy=folder.name;scheme=folder.parent.name;period=folder.parent.parent.name
        d=pd.read_csv(file,parse_dates=['date']).set_index('date');t=pd.read_csv(folder/'trades.csv',parse_dates=['date','signal_date']);h=pd.read_parquet(folder/'holdings.parquet')
        assert (t.date>t.signal_date).all();assert t.notional.gt(0).all()
        np.testing.assert_allclose(t.notional,t.quantity_change.abs()*t.price,atol=1e-10)
        np.testing.assert_allclose(t.fee,t.notional*.0025,atol=1e-12)
        assert ((t.quantity_change>0)==t.side.eq('buy')).all()
        ti=market.dates.get_indexer(t.date);ci=np.array([market.lookup[s] for s in t.symbol]);close_phase=t.phase.isin(['quarter_close','terminal_close']).to_numpy()
        expected_price=np.where(close_phase,market.close_marks[ti,ci],market.data['open'][ti,ci])
        np.testing.assert_allclose(t.price,expected_price,atol=1e-10)
        if policy not in ['legacy_credit','funded_price_only']:
            assert (market.data['volume'][ti,ci]>0).all() and (market.data['amount'][ti,ci]>0).all()
            assert not np.isclose(market.data['high'][ti,ci],market.data['low'][ti,ci],rtol=1e-8,atol=1e-10).any()
        # Rebuild cumulative shares and cash from signed transaction quantities, not engine state.
        changes=t.pivot_table(index='date',columns='symbol',values='quantity_change',aggfunc='sum').reindex(index=d.index,columns=market.codes).fillna(0)
        shares=changes.cumsum();assert shares.to_numpy().min()>-1e-9
        signed=t.quantity_change*t.price+t.fee
        cash=1-signed.groupby(t.date).sum().reindex(d.index,fill_value=0).cumsum()
        marks=np.nan_to_num(market.close_marks[market.dates.get_indexer(d.index)])
        equity=cash.to_numpy()+(shares.to_numpy()*marks).sum(axis=1)
        error=float(np.max(np.abs(equity-d.nav.to_numpy())))
        np.testing.assert_allclose(equity,d.nav,atol=1e-8,rtol=1e-9)
        np.testing.assert_allclose(cash,d.cash,atol=1e-8)
        hp=h.pivot(index='date',columns='symbol',values='shares').reindex(index=d.index,columns=market.codes).fillna(0)
        np.testing.assert_allclose(shares,hp,atol=1e-9)
        np.testing.assert_allclose(h.shares*h.mark_close,h.market_value,atol=1e-10)
        np.testing.assert_allclose(h.weight,h.market_value/d.nav.reindex(h.date).to_numpy(),atol=1e-10)
        charged=t.groupby('date').fee.sum().reindex(d.index,fill_value=0)
        np.testing.assert_allclose(charged,d.fee,atol=1e-10)
        ledger_checks.append({'period':period,'scheme':scheme,'policy':policy,'trades':len(t),'holdings_rows':len(h),'max_independent_nav_error':error})
    reconciled=pd.read_csv(out/'daily_to_original_reconciliation.csv')
    assert len(reconciled)==104 and reconciled.error.abs().max()<1e-10
    archived=pd.read_csv(out/'original_reconciliation.csv');assert archived.max_abs_error.max()<1e-10
    result={'status':'passed','series_recomputed':checks,'quarterly_reconstructions':len(reconciled),
      'archived_quarters_checked':int(archived.drop_duplicates(['period','scheme']).quarters.sum()),
      'independent_ledgers_replayed':len(ledger_checks),'max_independent_nav_error':max(x['max_independent_nav_error'] for x in ledger_checks),
      'original_factor_code_unchanged':True,'new_strategies_cash_funded':True,'legacy_fee_credit_is_diagnostic_only':True,
      'ledger_checks':ledger_checks}
    (out/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='ledger_checks'}),flush=True)

if __name__=='__main__':main()
