"""§11 experiment: item-item co-occurrence retrieval vs SVD recency baseline.

scores_i = sum_{h in history} w_h * cooc(i, h)   with recency weights
        = (X_csc @ (X_csc[H].T @ w))_i
X = binary user x item matrix from the training split (catalog only).
Also test popularity normalisation sim = cooc / pop^beta, and a blend with SVD.
"""
import sys
from pathlib import Path
import json, time
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse import diags
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from harness.core.context import load_context
from harness.core.paths import CACHE

t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.1f}s]', *a, flush=True)

NS = load_context()
F, pop, ix = NS['F'], NS['pop'], NS['ix']
train, val, test, past = NS['train'], NS['val'], NS['test'], NS['past']
POS, K, M, SEED = NS['POS'], NS['K'], NS['M'], NS['SEED']
episodes, unit = NS['episodes'], NS['unit']
TEST_USERS, VAL_USERS, B = NS['TEST_USERS'], NS['VAL_USERS'], NS['B']

# ---------------- build binary user x item matrix (train only) ----------------
d = train[train.parent_asin.isin(ix)][['user_id', 'parent_asin']]
code, _ = pd.factorize(d.user_id, sort=False)
item = d.parent_asin.map(ix).to_numpy(dtype=np.int64)
X = csr_matrix((np.ones(len(d), np.float32), (code, item)),
               shape=(int(code.max()) + 1, len(F)))
X.sum_duplicates()
X.data[:] = 1.0
log('X', X.shape, 'nnz', X.nnz)
Xcsc = X.tocsc()                       # items x users (column indexing by item)
Xcsr_T = X.T.tocsr()                   # items x users, row indexing by item -> for gather
item_pop = np.asarray(X.sum(axis=0)).ravel()   # co-occurrence degree per item
log('item_pop built, mean %.1f' % item_pop.mean())

def recency_weights(L, tau):
    return np.exp(-(L - 1 - np.arange(L)) / tau)

def cooc_scores(hist, tau=3.0, maxlen=20, beta=0.0):
    H = np.asarray(hist[-maxlen:], dtype=np.int64)
    if len(H) == 0:
        return np.zeros(len(F))
    w = recency_weights(len(H), tau)
    # v_u = sum_h w_h * X[item=h, user=u]  -> (n_users,)
    v = Xcsr_T[H].T.dot(w)             # (n_users,)
    s = Xcsc.T.dot(v) if False else X.T.dot(v)   # (n_items,) = X^T v
    if beta:
        s = s / (item_pop + 1e-9) ** beta
    return np.asarray(s).ravel()

def svd_scores(hist, tau=3.0, maxlen=20, w_rel=.85):
    H = np.asarray(hist[-maxlen:])
    if len(H) == 0:
        return .15 * pop
    ww = recency_weights(len(H), tau)
    p = unit((F[H] * ww[:, None]).sum(0))
    return w_rel * (1 + F @ p) / 2 + (1 - w_rel) * pop

def top_ids(r, seen, cap):
    s = np.asarray(r, np.float64).copy()
    if len(seen): s[np.fromiter(seen, dtype=int)] = -np.inf
    finite = np.flatnonzero(np.isfinite(s)); n = min(cap, len(finite))
    if not n: return np.array([], dtype=int)
    sc = s[finite]; cut = np.partition(sc, len(sc) - n)[len(sc) - n]
    above = finite[sc > cut]; ties = finite[sc == cut][:n - len(above)]
    cand = np.r_[above, ties]
    return cand[np.lexsort((cand, -s[cand]))]

def eval_recall(ep_iter, scorers, cap=M):
    rows = []
    for uid, history, blocks, audit in ep_iter:
        seen = set(history); h = history.copy()
        for ts, books, targets in blocks:
            if len(F) - len(seen) < K:
                audit['candidate_short_rows'] += len(books)
                new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new); continue
            audit['evaluated_rows'] += len(books)
            evt = [i for i in targets if i >= 0]
            if evt:
                tops = {nm: set(top_ids(fn(h), seen, cap).tolist()) for nm, fn in scorers.items()}
                for tg in evt:
                    rows.append(dict(user=uid, target=int(tg),
                                     **{nm: int(tg in tops[nm]) for nm in scorers}))
            new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new)
    return pd.DataFrame(rows)

def clustered_boot(tab, a, b, Bn=B, seed=SEED + 41):
    d = tab.groupby('user')[[a, b]].agg(['sum', 'count'])
    ds = (d[(b, 'sum')] - d[(a, 'sum')]).to_numpy(float)
    cnt = d[(b, 'count')].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(ds), size=(Bn, len(ds)))
    draws = ds[idx].sum(1) / cnt[idx].sum(1)
    return dict(diff=float(tab[b].mean() - tab[a].mean()),
                lo=float(np.quantile(draws, .025)), hi=float(np.quantile(draws, .975)),
                p=float(2 * min((draws <= 0).mean(), (draws >= 0).mean())))

SCORERS = {
    'svd_recency': lambda h: svd_scores(h),
    'cooc_b0.0': lambda h: cooc_scores(h, beta=0.0),
    'cooc_b0.3': lambda h: cooc_scores(h, beta=0.3),
    'cooc_b0.5': lambda h: cooc_scores(h, beta=0.5),
    'cooc_b0.7': lambda h: cooc_scores(h, beta=0.7),
    'blend': lambda h: 0.5 * (lambda z: (z - z.mean()) / (z.std() + 1e-12))(cooc_scores(h, beta=0.3))
                        + 0.5 * (lambda z: (z - z.mean()) / (z.std() + 1e-12))(svd_scores(h)),
}

# ---------------- validation selection ----------------
val_tab = eval_recall(episodes(train, val, VAL_USERS, SEED + 1), SCORERS)
val_m = val_tab.drop(columns=['user', 'target']).mean().sort_values(ascending=False)
log('VAL recall@100 (n=%d):\n' % len(val_tab) + val_m.round(5).to_string())
best = val_m.index[0]
log('best on val:', best)

# ---------------- test (full eligible cohort for power) ----------------
elig = int(NS['test_audit']['eligible_users'])
test_tab = eval_recall(episodes(past, test, elig, SEED + 2),
                       {'svd_recency': SCORERS['svd_recency'], 'best': SCORERS[best]})
test_m = test_tab.drop(columns=['user', 'target']).mean()
boot = clustered_boot(test_tab, 'svd_recency', 'best')
log('TEST full-cohort (n_targets=%d):' % len(test_tab), test_m.round(5).to_dict())
log('bootstrap best - svd_recency:', {k: round(v, 5) for k, v in boot.items()})

out = dict(val=val_m.round(6).to_dict(), best=best,
           test={c: float(test_m[c]) for c in test_m.index},
           n_test=int(len(test_tab)), boot=boot)
json.dump(out, open(str(CACHE / 'exp_cooc.json'), 'w'), indent=1)
test_tab.to_csv(str(CACHE / 'exp_cooc_test.csv'), index=False)
log('saved exp_cooc.json')
