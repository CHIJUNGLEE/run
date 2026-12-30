"""Reusable runner: execute the notebook's code cells in order with caching.

The notebook cells were extracted to harness/cell_XX.py.  We execute them in a
single namespace, skipping the pip-install cells and swapping japanize for a
no-op so plots render fine under Agg.
"""
import os, sys, time, pickle, re
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'

import matplotlib
matplotlib.use('Agg')
import builtins

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CACHE = HERE / 'cache'
CACHE.mkdir(exist_ok=True)


def _shim_modules():
    """Stub japanize_matplotlib so Japanese fonts do not fail."""
    import types
    if 'japanize_matplotlib' not in sys.modules:
        m = types.ModuleType('japanize_matplotlib')
        sys.modules['japanize_matplotlib'] = m


def clean(src: str) -> str:
    src = re.sub(r'^!pip.*$', '', src, flags=re.M)
    return src


def run_cells(indices, ns=None, verbose=True):
    if ns is None:
        ns = {}
    _shim_modules()
    ns.setdefault('__name__', '__main__')
    for i in indices:
        path = HERE / f'cell_{i:02d}.py'
        src = clean(path.read_text())
        t0 = time.time()
        if verbose:
            print(f'>>> cell {i} ...', flush=True)
        exec(compile(src, str(path), 'exec'), ns)
        if verbose:
            print(f'<<< cell {i} done in {time.time()-t0:.1f}s', flush=True)
    return ns
