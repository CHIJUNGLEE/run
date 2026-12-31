"""Single source of truth for every path used by the research harness.

Layout (see harness/README.md and docs/06_code_map.md)::

    <repo root>/
      Amazon_Books_DynamicDPP_第1段_整理版.ipynb   <- the thesis notebook (§1..§13)
      harness/
        core/        runner.py  context.py  mrr_tools.py  paths.py
        cells/       cell_02.py ... (verbatim copies of the notebook's code cells)
        experiments/ exp_*.py, diag_power.py, bench_prep.py, ...
        builders/    add_section9.py ... add_section13.py (append §N to the notebook)
        smoke/       smoke_section10.py ... (execute §N against the cached state)
        cache/       base.pkl + every JSON/CSV/pickle result (git-ignored)
"""
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]     # .../harness
ROOT = HARNESS.parent                             # repo root (also the cwd for all runs)
CELLS = HARNESS / 'cells'
CACHE = HARNESS / 'cache'
DOCS = ROOT / 'docs'
NOTEBOOK = ROOT / 'Amazon_Books_DynamicDPP_第1段_整理版.ipynb'

# The expensive, reusable artifacts produced by harness/base_run.py.
BASE_PICKLE = CACHE / 'base.pkl'

CACHE.mkdir(exist_ok=True)
