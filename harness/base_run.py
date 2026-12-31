"""Run the notebook's setup + main experiment (cells 2,4,6,8,10,12,14) and cache state."""
import sys, time, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root
from harness.core.runner import run_cells
from harness.core.paths import CACHE

NS = {}
t0 = time.time()
run_cells([2, 4, 6, 8, 10, 12, 14], NS)
print(f'base pipeline done in {time.time()-t0:.0f}s')

# Cache the expensive artifacts needed for iteration.
keep = ['train', 'val', 'test', 'ix', 'F', 'pop', 'past', 'params', 'result', 'cov',
        'summary', 'ci', 'source_counts', 'input_sha256', 'val_audit', 'test_audit',
        'val_variants', 'grid', 'rel', 'funnel']
state = {k: NS[k] for k in keep if k in NS}
with open(CACHE / 'base.pkl', 'wb') as f:
    pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
print('cached', sorted(state))
print(NS['summary'].to_string())
