"""Batch runner: all six new domains, XGBoost, eval_n<=1000, k_lof=20, seed=42."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings('ignore')
import pandas as pd
from run_newdomains import run_domain, TABLES

DOMAINS = ['taiwan', 'gmsc', 'adult', 'credit_risk', 'corporate', 'compas']
summaries, groups = [], []
for d in DOMAINS:
    t0 = time.time()
    print(f'\n########## {d} ##########', flush=True)
    try:
        s, bg, _, _ = run_domain(d, eval_n=1000, verbose=True)
        summaries.append(s); groups.append(bg)
        print(f'[{d}] done in {time.time()-t0:.0f}s  Hard delta: '
              + ', '.join(f"{r.group}={r.Delta_pct:+.2f}%" for r in bg.itertuples()), flush=True)
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f'[{d}] FAILED: {e}', flush=True)

if summaries:
    pd.DataFrame(summaries).to_csv(f'{TABLES}/ALL_summary.csv', index=False)
    pd.concat(groups, ignore_index=True).to_csv(f'{TABLES}/ALL_bds_by_group.csv', index=False)
    print('\n=== SAVED ALL_summary.csv + ALL_bds_by_group.csv ===', flush=True)
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
