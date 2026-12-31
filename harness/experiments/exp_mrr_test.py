"""§13: single test evaluation of the MRR-selected policies.

Validation (all eligible users) outcome -> selection:
  old objective  (ndcg + 0.02*ILD)        : fixed_0  (alpha=0; worst MRR of the grid)
  new objective  (max ILD s.t. MRR_cond >= 0.99 * relevance MRR_cond, z-kernel)
                                          : z_fixed_1 (alpha=1)
Test is evaluated ONCE for: relevance, fixed_0, dynamic(0,2), z_fixed_1, z_fixed_2.
"""
import sys
from pathlib import Path
import json, time
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from harness.core.context import load_context
from harness.core.mrr_tools import mrr_replay, summarise, cluster_boot
from harness.core.paths import CACHE

t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.1f}s]', *a, flush=True)

NS = load_context()
train, val, test, past = NS['train'], NS['val'], NS['test'], NS['past']
SEED, TEST_USERS, B = NS['SEED'], NS['TEST_USERS'], NS['B']
elig_n = int(NS['test_audit']['eligible_users'])

variants = {
    'relevance': None,
    'fixed_0': (0.0, 0.0),
    'dynamic_0_2': (0.0, 2.0),
    'z_fixed_1': ('z', 1.0, 4.0),   # z-kernel, alpha=1 constant (lo=hi=1)
    'z_fixed_2': ('z', 2.0, 2.0),
}
# alpha = hi - (hi-lo)*d ; with lo==hi==a -> alpha=a constantly
variants['z_fixed_1'] = ('z', 1.0, 1.0)
variants['z_fixed_2'] = ('z', 2.0, 2.0)

log('test replay (1500 users) ...')
te = mrr_replay(NS, past, test, TEST_USERS, SEED + 2, variants)
log('rows', len(te))
g = summarise(te, NS['ILD_WEIGHT'])
log('TEST 1500 table:\n' + g.round(6).to_string())
te.to_pickle(str(CACHE / 'test_mrr.pkl'))

log('full-cohort test replay ...')
tef = mrr_replay(NS, past, test, elig_n, SEED + 2, variants)
gf = summarise(tef, NS['ILD_WEIGHT'])
log('TEST full-cohort table:\n' + gf.round(6).to_string())
tef.to_pickle(str(CACHE / 'test_mrr_full.pkl'))

boots = []
for df, tag in ((te, 'test_1500'), (tef, 'test_full')):
    for a, b in (('relevance', 'fixed_0'), ('relevance', 'z_fixed_1'),
                 ('fixed_0', 'z_fixed_1'), ('relevance', 'z_fixed_2'),
                 ('relevance', 'dynamic_0_2')):
        for col in ('rr', 'ild'):
            r = cluster_boot(df, a, b, col, Bn=B, seed=SEED + 61)
            r.update(setting=tag, a_pol=a, b_pol=b, metric=col)
            boots.append(r)
bd = pd.DataFrame(boots)[['setting', 'a_pol', 'b_pol', 'metric', 'a', 'b', 'diff', 'lo', 'hi', 'p']]
log('bootstrap:\n' + bd.round(6).to_string())
bd.to_csv(str(CACHE / 'test_mrr_boot.csv'), index=False)

json.dump(dict(test_1500=g.round(8).to_dict(), test_full=gf.round(8).to_dict(),
               boot=bd.round(8).to_dict('records')),
          open(str(CACHE / 'exp_mrr_test.json'), 'w'), indent=1, default=str)
log('saved exp_mrr_test.json')
