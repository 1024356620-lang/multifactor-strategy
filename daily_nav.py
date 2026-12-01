"""Cash-funded daily NAV entry point; old close-only implementation is archived.
New API: compute_daily_nav(Market(prices), targets, policy="delta", cost_bps=25).
Returns daily equity, trades and daily holdings. Requires open prices and dated targets.
"""
from pathlib import Path
import sys,argparse
from research.daily_engine import Market,simulate,metrics

def compute_daily_nav(market,targets,policy="delta",cost_bps=25,keep_holdings=True):
    if not isinstance(market,Market):
        raise TypeError("Use Market with open/close/volume/amount/high/low prices and dated targets. Legacy close-only API retired; see README.md.")
    return simulate(market,targets,policy,cost_bps,keep_holdings)

daily_metrics=metrics

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--verify-only",action="store_true");args=parser.parse_args()
    sys.path.insert(0,str(Path(__file__).parent/"research"))
    if not args.verify_only:
        from signals import prepare
        from run_daily_upgrade import main as run
        prepare();run()
    from verify_daily_upgrade import main as verify
    verify()
    print("Daily accounting verified. Public result summary: python project.py report")
