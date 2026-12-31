"""Runner: execute the notebook's code cells in order against a shared namespace.

The notebook cells were extracted verbatim to ``harness/cells/cell_XX.py``.
We execute them in a single dict, stripping ``!pip`` lines and stubbing
``japanize_matplotlib`` so plots render under Agg.

Public API
----------
run_cells(indices, ns=None, verbose=True) -> ns
    Execute cell_02.py, cell_04.py, ... in order inside ``ns``.
"""
import os, sys, time, re
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'

import matplotlib
matplotlib.use('Agg')

from .paths import HARNESS, CELLS, CACHE   # noqa: E402  (must come after env setup)


def _shim_modules():
    """Stub japanize_matplotlib so Japanese fonts do not fail."""
    import types
    if 'japanize_matplotlib' not in sys.modules:
        sys.modules['japanize_matplotlib'] = types.ModuleType('japanize_matplotlib')


def clean(src: str) -> str:
    """Drop shell magics that only work inside a notebook kernel."""
    return re.sub(r'^!pip.*$', '', src, flags=re.M)


def cell_path(i: int) -> Path:
    return CELLS / f'cell_{i:02d}.py'


def run_cells(indices, ns=None, verbose=True):
    """Run the listed notebook cells in order inside ``ns`` and return it."""
    if ns is None:
        ns = {}
    _shim_modules()
    ns.setdefault('__name__', '__main__')
    for i in indices:
        path = cell_path(i)
        src = clean(path.read_text())
        t0 = time.time()
        if verbose:
            print(f'>>> cell {i} ...', flush=True)
        exec(compile(src, str(path), 'exec'), ns)
        if verbose:
            print(f'<<< cell {i} done in {time.time()-t0:.1f}s', flush=True)
    return ns
