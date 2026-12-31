"""Smoke-test §13 cells against the cached base state."""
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
NS['elig_n'] = int(NS['test_audit']['eligible_users'])

nb = json.load(open(NS_NOTEBOOK))
code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
s13 = [s for s in code if s.lstrip().startswith('# 13.')]
log('cells: §13', len(s13))

for k, s in enumerate(s13):
    log('13-cell', k, s.splitlines()[0][:58])
    exec(compile(s, f'c13_{k}', 'exec'), NS)
    log('  OK')
log('SECTION 13 SMOKE TEST PASSED')
