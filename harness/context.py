"""Load cached base state + re-run cheap definition cells (2,4,12)."""
import sys, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner import run_cells, CACHE

def load_context(extra_cells=()):
    NS = pickle.load(open(CACHE / 'base.pkl', 'rb'))
    # re-run cheap cell 2 (plt/mp), 4 (constants), 12 (functions)
    run_cells([2, 4, 12], NS)
    if extra_cells:
        run_cells(list(extra_cells), NS)
    return NS
