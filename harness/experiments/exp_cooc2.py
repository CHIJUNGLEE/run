"""§11 refinement: full validation grid for item-item co-occurrence retrieval,
then a single test evaluation and matched-replay check.
"""
import sys
from pathlib import Path
import json, time
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix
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

# binary user x item matrix from TRAIN only
d = train[train.parent_asin.isin(ix)][['user_id', 'parent_asin']]
code, _ = pd.factorize(d.user_id, sort=False)
item = d.parent_asin.map(ix).to_numpy(dtype=np.int64)
X = csr_matrix((np.ones(len(d), np.float32), (code, item)),
               shape=(int(code.max()) + 1, len(F)))
X.sum_duplicates(); X.data[:] = 1.0
XT = X.T.tocsr()                                    # item x user
item_pop = np.asarray(X.sum(axis=0)).ravel().astype(np.float64)
# normalise pmi-like: cooc(i,h) / (pop_i^beta)
popneg = item_pop.clip(min=1.0)
log('X', X.shape, 'nnz', X.nnz, 'item_pop mean %.1f' % item_pop.mean())

def rec_w(L, tau):
    return np.exp(-(L - 1 - np.arange(L)) / tau)

def cooc_raw(H, tau, maxlen):
    H = np.asarray(H[-maxlen:], dtype=np.int64)
    if len(H) == 0:
        return None
    w = rec_w(len(H), tau)
    v = np.asarray(XT[H].T.dot(w)).ravel()      # users: sum_h w_h * 1[user reviewed h]
    return np.asarray(XT.dot(v)).ravel()        # items: sum_u X[u,i] v[u]  (XT = items x users)

def cooc_scores(H, tau=3.0, maxlen=20, beta=0.3):
    s = cooc_raw(H, tau, maxlen)
    if s is None:
        return np.zeros(len(F))
    if beta:
        s = s / popneg ** beta
    return s

def svd_scores(H, tau=3.0, maxlen=20, w_rel=.85):
    H = np.asarray(H[-maxlen:])
    if len(H) == 0:
        return .15 * pop
    ww = rec_w(len(H), tau)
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
    cnt = (d[(b, 'count')]).to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(ds), size=(Bn, len(ds)))
    draws = ds[idx].sum(1) / cnt[idx].sum(1)
    return dict(diff=float(tab[b].mean() - tab[a].mean()),
                lo=float(np.quantile(draws, .025)), hi=float(np.quantile(draws, .975)),
                p=float(2 * min((draws <= 0).mean(), (draws >= 0).mean())))

# ---------- validation grid ----------
val_scorers = {'svd_recency': lambda h: svd_scores(h)}
for tau in (1.5, 3.0, 5.0, 10.0):
    for beta in (0.0, 0.2, 0.3, 0.5):
        val_scorers[f'cooc_t{tau}_b{beta}'] = (lambda t, b: lambda h: cooc_scores(h, tau=t, beta=b))(tau, beta)
val_tab = eval_recall(episodes(train, val, VAL_USERS, SEED + 1), val_scorers)
val_m = val_tab.drop(columns=['user', 'target']).mean().sort_values(ascending=False)
log('VAL top 12 (n=%d):\n' % len(val_tab) + val_m.head(12).round(5).to_string())
best = val_m.index[0]
log('BEST (val):', best)

# blend of best cooc + svd, weight chosen on val
def z(x): return (x - x.mean()) / (x.std() + 1e-12)
blend_scorers = {}
for a in (0.25, 0.5, 0.75):
    blend_scorers[f'blend_{a}'] = (lambda a, bn: lambda h: a * z(cooc_scores(h, tau=float(bn.split('_t')[1].split('_')[0]),
                                                                       beta=float(bn.split('_b')[1])))
                                                  + (1 - a) * z(svd_scores(h)))(a, best)
if best.startswith('cooc'):
    val_blend = eval_recall(episodes(train, val, VAL_USERS, SEED + 1),
                            {'svd_recency': val_scorers['svd_recency'], 'best': val_scorers[best],
                             **blend_scorers})
    vb = val_blend.drop(columns=['user', 'target']).mean().sort_values(ascending=False)
    log('VAL blend:\n' + vb.round(5).to_string())
    best2 = vb.index[0]
else:
    best2 = best
log('FINAL val choice:', best2)

# ---------- test (full eligible cohort) ----------
elig = int(NS['test_audit']['eligible_users'])
sel = {'svd_recency': val_scorers['svd_recency'],
       'best': (val_scorers[best] if best2 in (best, 'best') else blend_scorers[best2])}
test_tab = eval_recall(episodes(past, test, elig, SEED + 2), sel)
tm = test_tab.drop(columns=['user', 'target']).mean()
boot = clustered_boot(test_tab, 'svd_recency', 'best')
log('TEST full-cohort (n_targets=%d):' % len(test_tab), tm.round(5).to_dict())
log('bootstrap best - svd_recency:', {k: round(v, 5) for k, v in boot.items()})

# also the notebook's 1500-user setting for comparability
test_tab1500 = eval_recall(episodes(past, test, TEST_USERS, SEED + 2), sel)
tm1500 = test_tab1500.drop(columns=['user', 'target']).mean()
boot1500 = clustered_boot(test_tab1500, 'svd_recency', 'best')
log('TEST 1500-user: ', tm1500.round(5).to_dict(), {k: round(v, 5) for k, v in boot1500.items()})

out = dict(val_top=val_m.head(20).round(6).to_dict(), best=best, final=best2,
           test_full={c: float(tm[c]) for c in tm.index}, n_test_full=int(len(test_tab)),
           boot_full=boot,
           test_1500={c: float(tm1500[c]) for c in tm1500.index}, n_test_1500=int(len(test_tab1500)),
           boot_1500=boot1500)
json.dump(out, open(str(CACHE / 'exp_cooc2.json'), 'w'), indent=1)
test_tab.to_csv(str(CACHE / 'exp_cooc2_test.csv'), index=False)
log('saved exp_cooc2.json')
