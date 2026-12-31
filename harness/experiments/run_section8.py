"""Run the notebook's §8 (two-tower) cells from cached base state."""
import sys, time, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from harness.core.runner import run_cells
from harness.core.paths import CACHE
from harness.core.context import load_context

NS = load_context([16])
NS['MODE'] = 'BOOKS'
t0 = time.time()
run_cells([18, 19, 21, 23], NS)
print(f'section 8 through recall(C) done in {time.time()-t0:.0f}s')
run_cells([25, 27], NS)
print(f'all done in {time.time()-t0:.0f}s')

with open(CACHE / 'section8.pkl', 'wb') as f:
    pickle.dump({k: NS[k] for k in ('model', 'TT_CFG', 'best_epoch', 'best_val',
                                     'recall_by_C', 'replay_cmp', 'summary_tt',
                                     'epoch_log', 'Cs', 'n_targets') if k in NS}, f)
print(NS['recall_by_C'].to_string())
print(NS['replay_cmp'][['candidate_source', 'policy', 'hit', 'ndcg', 'slate_ild']].to_string())
