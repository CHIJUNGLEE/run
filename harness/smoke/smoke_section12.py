"""Smoke-test §10 -> §11 -> §12 cells against cached base state."""
import sys
from pathlib import Path
import json, time
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from harness.core.context import load_context
from harness.core.paths import NOTEBOOK as NS_NOTEBOOK

t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.1f}s]', *a, flush=True)

NS = load_context()
rel = NS['summary'][NS['summary'].policy == 'relevance'].iloc[0]
NS['rel'] = rel
NS['funnel'] = [('① 高評価レビュー', int(rel.positive_reviews)),
                ('② 学習カタログ内', int(rel.positive_reviews * rel.target_in_catalog)),
                ('③ 候補M冊内', int(rel.positive_reviews * rel.target_in_candidates)),
                ('④ 最終2冊に的中', int(rel.hits))]
NS['MODE'] = 'BOOKS'

nb = json.load(open(NS_NOTEBOOK))
code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
s10 = [s for s in code if s.lstrip().startswith('# 10.')]
s11 = [s for s in code if s.lstrip().startswith('# 11.')]
s12 = [s for s in code if s.lstrip().startswith('# 12.')]
log('cells: §10', len(s10), '§11', len(s11), '§12', len(s12))

for k, s in enumerate(s10):
    exec(compile(s, f'c10_{k}', 'exec'), NS)
log('§10 done')
for k, s in enumerate(s11):
    exec(compile(s, f'c11_{k}', 'exec'), NS)
log('§11 done')
for k, s in enumerate(s12):
    log('12-cell', k, s.splitlines()[0][:55])
    exec(compile(s, f'c12_{k}', 'exec'), NS)
    log('  OK')
log('SECTION 12 SMOKE TEST PASSED')
