"""§12: (a) candidate union (cooc ∪ svd) recall(C) curves,
       (b) matched replay with cooc candidates (downstream Hit@2/NDCG),
       (c) co-occurrence as DPP kernel similarity S.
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
replay, kernel, greedy, ild = NS['replay'], NS['kernel'], NS['greedy'], NS['ild']

# ---- co-occurrence matrix (train only) ----
d = train[train.parent_asin.isin(ix)][['user_id', 'parent_asin']]
code, _ = pd.factorize(d.user_id, sort=False)
item = d.parent_asin.map(ix).to_numpy(dtype=np.int64)
X = csr_matrix((np.ones(len(d), np.float32), (code, item)),
               shape=(int(code.max()) + 1, len(F)))
X.sum_duplicates(); X.data[:] = 1.0
XT = X.T.tocsr()
ipop = np.asarray(X.sum(axis=0)).ravel().astype(np.float64).clip(min=1.0)
TAU, BETA = 3.0, 0.3
log('X', X.shape, 'nnz', X.nnz)

def cooc_scores(H, tau=TAU, beta=BETA, maxlen=20):
    H = np.asarray(H[-maxlen:], dtype=np.int64)
    if len(H) == 0:
        return np.zeros(len(F))
    w = np.exp(-(len(H) - 1 - np.arange(len(H))) / tau)
    v = np.asarray(XT[H].T.dot(w)).ravel()
    s = np.asarray(XT.dot(v)).ravel()
    return s / ipop ** beta if beta else s

def svd_scores(H, tau=TAU, maxlen=20):
    H = np.asarray(H[-maxlen:])
    if len(H) == 0:
        return .15 * pop
    ww = np.exp(-(len(H) - 1 - np.arange(len(H))) / tau)
    p = unit((F[H] * ww[:, None]).sum(0))
    return .85 * (1 + F @ p) / 2 + .15 * pop

def z(x): return (x - x.mean()) / (x.std() + 1e-12)

def top_ids(r, seen, cap):
    s = np.asarray(r, np.float64).copy()
    if len(seen): s[np.fromiter(seen, dtype=int)] = -np.inf
    finite = np.flatnonzero(np.isfinite(s)); n = min(cap, len(finite))
    if not n: return np.array([], dtype=int)
    sc = s[finite]; cut = np.partition(sc, len(sc) - n)[len(sc) - n]
    above = finite[sc > cut]; ties = finite[sc == cut][:n - len(above)]
    cand = np.r_[above, ties]
    return cand[np.lexsort((cand, -s[cand]))]

# ---------- (a) recall(C) curves: svd, cooc, union, blend ----------
Cs = [c for c in (50, 100, 200, 500) if c <= len(F)]
CMAX = max(Cs)
hits = {k: {c: 0 for c in Cs} for k in ('svd', 'cooc', 'union', 'blend')}
nt = 0
elig = int(NS['test_audit']['eligible_users'])
for uid, history, blocks, audit in episodes(past, test, elig, SEED + 2):
    seen = set(history); h = history.copy()
    for ts, books, targets in blocks:
        if len(F) - len(seen) < K:
            audit['candidate_short_rows'] += len(books)
            new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new); continue
        audit['evaluated_rows'] += len(books)
        evt = [i for i in targets if i >= 0]
        if evt:
            ss = svd_scores(h); sc = cooc_scores(h)
            rank_of = {
                'svd': top_ids(ss, seen, CMAX),
                'cooc': top_ids(sc, seen, CMAX),
                'blend': top_ids(z(sc) + z(ss), seen, CMAX),
            }
            rank_of['union'] = np.r_[rank_of['svd'], rank_of['cooc']]
            for tg in evt:
                nt += 1
                for k, arr in rank_of.items():
                    w = np.where(arr == tg)[0]
                    if len(w):
                        rk = int(w[0])
                        for c in Cs:
                            if rk < c: hits[k][c] += 1
        new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new)

curve = pd.DataFrame([dict(C=c, **{k: hits[k][c] / nt for k in hits}) for c in Cs])
log('recall(C) full-cohort (n_targets=%d):\n' % nt + curve.round(5).to_string(index=False))

# note: union rank uses concatenation (svd first) — that is a *set* union only when C >= both;
# report set-union recall at C properly:
# recompute set union at each C
hits_u = {c: 0 for c in Cs}
nt2 = 0
for uid, history, blocks, audit in episodes(past, test, elig, SEED + 2):
    seen = set(history); h = history.copy()
    for ts, books, targets in blocks:
        if len(F) - len(seen) < K:
            audit['candidate_short_rows'] += len(books)
            new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new); continue
        audit['evaluated_rows'] += len(books)
        evt = [i for i in targets if i >= 0]
        if evt:
            us = {c: set(top_ids(svd_scores(h), seen, c).tolist()) | set(top_ids(cooc_scores(h), seen, c).tolist())
                  for c in Cs}
            for tg in evt:
                nt2 += 1
                for c in Cs:
                    if tg in us[c]: hits_u[c] += 1
        new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new)
curve['union_proper'] = [hits_u[c] / nt2 for c in Cs]
log('set-union recall(C):\n' + curve[['C', 'union_proper']].round(5).to_string(index=False))

# ---------- (b) matched replay with cooc candidates ----------
params = NS['params']
orig_rc = NS['ranked_candidates']
def rc_cooc(history, seen, extra=()):
    r = cooc_scores(history)
    cand = top_ids(r, set(seen) | set(extra), M)
    return cand, r[cand]
try:
    NS['ranked_candidates'] = rc_cooc
    res_cooc, cov_cooc, aud_cooc = replay(past, test, TEST_USERS, SEED + 2, params)
finally:
    NS['ranked_candidates'] = orig_rc
log('replay(cooc) done')

def hd(df, nm):
    p = df[df.pos > 0]
    return dict(cand=nm, hit=float(p.hit.mean()), ndcg=float(p.ndcg.mean()), hits=int(p.hits.sum()),
                n_pos=int(len(p)), retrieved=float(p.retrieved.sum() / p.pos.sum()),
                ild=float(df.ild.mean()))

cmp = pd.DataFrame([hd(NS['result'], 'current(svd)'), hd(res_cooc, 'cooc')])
log('matched replay:\n' + cmp.round(5).to_string(index=False))

# ---------- (c) co-occurrence as kernel similarity S ----------
# Build a low-rank item representation from the co-occurrence matrix for the kernel:
# use normalized co-occurrence rows as similarity via truncated factorization is expensive;
# instead approximate: similarity(i,j) = cos(cooc_row_i, cooc_row_j) is 29888x29888 — too big.
# Cheaper: use the svd-shaped surrogate: P = X^T X restricted to candidate set only.
# For a candidate set (<=100), compute S = cos(cooc rows) exactly via XT @ XT[cand].T.
cand_sim_rows = []
def kernel_cooc(cand, r, alpha):
    f = F[cand].astype(float); sim = f @ f.T
    sim.flat[::len(cand) + 1] += NS['RIDGE']
    q = np.exp(.5 * alpha * (r.astype(float) - max(r)))
    return sim * np.outer(q, q)

# For speed, only measure on 40 users: compare DPP slate ILD with SVD-sim vs cooc-sim
# cooc similarity restricted to candidates: rows of XT are user-incidence vectors over 222k users.
# normalise rows then S = XT[cand] @ XT[cand].T (100 x 222k sparse x dense) -> doable for a few.
def kernel_cooc_true(cand, r, alpha):
    C = XT[cand].astype(np.float64)          # (k, n_users) sparse
    nrm = np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel()); nrm[nrm < 1e-9] = 1.0
    S = (C @ C.T).toarray() / np.outer(nrm, nrm)
    S.flat[::len(cand) + 1] += NS['RIDGE']
    q = np.exp(.5 * alpha * (r.astype(float) - max(r)))
    return S * np.outer(q, q)

rows_s = []
orig_kernel = kernel
try:
    for uid, history, blocks, audit in episodes(past, test, 40, SEED + 2):
        seen = set(history); h = history.copy()
        for ts, books, targets in blocks:
            if len(F) - len(seen) < K:
                audit['candidate_short_rows'] += len(books)
                new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new); continue
            audit['evaluated_rows'] += len(books)
            r = cooc_scores(h); cand = top_ids(r, seen, M)
            rc = r[cand]
            sel_svd = greedy(kernel_cooc(cand, rc, 2.0), K)
            sel_cooc = greedy(kernel_cooc_true(cand, rc, 2.0), K)
            ids_s = cand[np.asarray(sorted(sel_svd))]; ids_c = cand[np.asarray(sorted(sel_cooc))]
            rows_s.append(dict(kind='svd_sim', ild=ild(ids_s), hit=len(set(ids_s) & set(t for t in targets if t >= 0))))
            rows_s.append(dict(kind='cooc_sim', ild=ild(ids_c), hit=len(set(ids_c) & set(t for t in targets if t >= 0))))
            new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new)
finally:
    pass
sim_df = pd.DataFrame(rows_s).groupby('kind')[['ild', 'hit']].mean()
log('kernel similarity comparison (alpha=2, 40 users):\n' + sim_df.round(4).to_string())

out = dict(curve=curve.round(6).to_dict('records'), n_targets=nt,
           replay=cmp.round(6).to_dict('records'), sim=sim_df.round(6).to_dict())
json.dump(out, open(str(CACHE / 'exp_union.json'), 'w'), indent=1, default=str)
res_cooc.to_pickle(str(CACHE / 'res_cooc.pkl'))
log('saved exp_union.json')
