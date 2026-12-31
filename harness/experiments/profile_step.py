"""Profile pieces of the notebook's two-tower training (background-safe)."""
import sys, time, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from harness.core.runner import run_cells
from harness.core.paths import CACHE
from harness.core.context import load_context
from pathlib import Path as P
import numpy as np

def log(*a):
    print(f'[{time.time()-T0:7.1f}s]', *a, flush=True)

T0 = time.time()
NS = load_context()
NS['MODE'] = 'BOOKS'
exec(compile((P(__file__).resolve().parent / 'cell_18.py').read_text(), 'cell18', 'exec'), NS)
log('cell18 done')
src = (P(__file__).resolve().parent / 'cell_19.py').read_text()
cut = src.index('BETA1, BETA2, EPS_ADAM')
exec(compile(src[:cut], 'cell19_defs', 'exec'), NS)
log('cell19 defs done; events=', len(NS['train_ev']), 'val_state', len(NS['val_state']))

mdl = NS['model']; TT = NS['TT_CFG']; ev = NS['train_ev']; seqs = NS['train_seqs']
rng = NS['order_rng']; Bn = NS['batch_eff']
print('batch_eff', Bn, 'nbatches', len(ev)//Bn, flush=True)

sel = rng.permutation(len(ev))[:Bn]
pos_idx = ev[sel][:, :2]; tgt = ev[sel][:, 2]

t=time.time(); Uin,H,U = NS['batch_user_vec'](mdl, seqs, pos_idx, TT['max_hist']); log('batch_user_vec', round(time.time()-t,3))
t=time.time(); negs = rng.choice(len(NS['q_neg']), size=(Bn, TT['negs']), p=NS['q_neg']); log('sample negs', round(time.time()-t,3))
t=time.time()
items = np.concatenate([tgt[:, None], negs], axis=1)
Vn = NS['unit_rows'](mdl.E[items]); log('gather+unit', round(time.time()-t,3))
t=time.time(); logits = np.einsum('bd,bkd->bk', U, Vn)/TT['tau']; log('einsum', round(time.time()-t,3))
t=time.time(); dl = np.exp(logits - logits.max(1, keepdims=True)); dl /= dl.sum(1, keepdims=True); log('softmax', round(time.time()-t,3))
t=time.time(); gV = dl[..., None] * U[:, None, :]; log('gV', round(time.time()-t,3))
t=time.time()
gE = np.zeros_like(mdl.E)
np.add.at(gE, items.ravel(), gV.reshape(-1, TT['dim']))
log('add.at', round(time.time()-t,3))
t=time.time(); gU = (dl[..., None] * Vn).sum(1); log('gU', round(time.time()-t,3))
t=time.time(); gW2 = H.T @ gU; gH = gU @ mdl.W2.T; gUin = gH*(H>0); gW1 = Uin.T@gUin; log('mlp grads', round(time.time()-t,3))
t=time.time(); r = NS['tt_val_recall'](mdl, 100); log('tt_val_recall', round(time.time()-t,2), r)
