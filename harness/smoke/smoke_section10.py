"""Smoke-test §10 cells against cached base state."""
import sys
from pathlib import Path
import json, time
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from harness.core.context import load_context
from harness.core.paths import NOTEBOOK as NS_NOTEBOOK

t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.1f}s]', *a, flush=True)

NS = load_context()          # cells 2,4,12 + base.pkl
# Derived values the notebook computes in §5-§7; recompute from cached summary.
rel = NS['summary'][NS['summary'].policy == 'relevance'].iloc[0]
NS['rel'] = rel
NS['funnel'] = [('① 高評価レビュー', int(rel.positive_reviews)),
                ('② 学習カタログ内', int(rel.positive_reviews * rel.target_in_catalog)),
                ('③ 候補M冊内', int(rel.positive_reviews * rel.target_in_candidates)),
                ('④ 最終2冊に的中', int(rel.hits))]
NS['MODE'] = 'BOOKS'

nb = json.load(open(NS_NOTEBOOK))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
s10 = [s for s in cells if s.lstrip().startswith('# 10.')]
log('found', len(s10), 'section-10 code cells')

for k, s in enumerate(s10):
    log('running 10-cell', k, s.splitlines()[0][:60])
    exec(compile(s, f'cell10_{k}', 'exec'), NS)
    log('  OK')
log('SECTION 10 SMOKE TEST PASSED')
