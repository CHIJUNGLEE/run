"""Load the cached base state and re-run the cheap definition cells.

``load_context()`` unpickles ``harness/cache/base.pkl`` (produced once by
``harness/base_run.py``) and re-executes the three cheapest definition cells
so every experiment sees a coherent namespace:

    cell 2  imports + matplotlib figure helpers
    cell 4  constants (SEED, T1/T2, grids, ...)
    cell 12 kernel / greedy / ranked_candidates / episodes / measure / replay

Usage (from anywhere, with the repo root importable)::

    from harness.core.context import load_context
    NS = load_context()                 # dict: train, val, test, past, ix, F, pop, ...
    NS = load_context(extra_cells=(16,))  # also run §7's funnel cell, etc.

The dict is a plain namespace: pass it to ``exec`` for notebook cells or read
its keys directly (see docs/06_code_map.md for the full key list).
"""
import pickle

from .paths import BASE_PICKLE
from .runner import run_cells

#: The cells re-executed on top of the pickle (cheap, pure-definition cells).
DEFAULT_CELLS = (2, 4, 12)


def load_context(extra_cells=()):
    """Return the shared namespace backed by ``harness/cache/base.pkl``."""
    if not BASE_PICKLE.exists():
        raise FileNotFoundError(
            f'{BASE_PICKLE} not found. Run `python harness/base_run.py` once '
            '(needs the Amazon Books CSV; ~1 min after download).')
    with BASE_PICKLE.open('rb') as f:
        NS = pickle.load(f)
    run_cells(list(DEFAULT_CELLS) + list(extra_cells), NS)
    return NS
