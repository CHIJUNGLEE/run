"""§13: rank-based (MRR) validation objective redesign.

Definitions
-----------
policy ranking (for a candidate list `cand`, scores `r`, params):
  - relevance   : the candidate order (r descending)
  - DPP variants: the full greedy ordering of the DPP kernel L(alpha)
RR(step)  = 1 / rank(best-ranked valid target in the candidate list), 0 if none in candidates
MRR       = mean RR over all positive steps (pos>0)

Protocol: select on validation (all eligible users, 5419) -> evaluate once on test.
"""
import sys
from pathlib import Path
import json, time
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from harness.core.context import load_context
from harness.core.paths import CACHE

t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.1f}s]', *a, flush=True)

NS = load_context()
F, K, M = NS['F'], NS['K'], NS['M']
train, val, test, past = NS['train'], NS['val'], NS['test'], NS['past']
SEED, VAL_USERS, TEST_USERS, B = NS['SEED'], NS['VAL_USERS'], NS['TEST_USERS'], NS['B']
FIX_GRID, DYN_GRID = NS['FIX_GRID'], NS['DYN_GRID']
episodes = NS['episodes']
ranked_candidates = NS['ranked_candidates']
change = NS['change']; kernel = NS['kernel']; measure = NS['measure']


def greedy_order(L):
    """Full greedy MAP ordering of the DPP kernel L (falls back to remaining diag order)."""
    n = L.shape[0]
    g = L.diagonal().copy()
    C_ = np.zeros((n, n))
    order = []
    picked = np.zeros(n, dtype=bool)
    for h in range(n):
        gg = np.where(picked, -np.inf, g)
        j = int(np.argmax(gg))
        pivot = float(gg[j])
        if not np.isfinite(pivot) or pivot <= 1e-13:
            rest = [int(x) for x in np.argsort(-gg) if not picked[x]]
            order.extend(rest)
            break
        v = L[j] - C_[:h, j] @ C_[:h]
        C_[h] = v / np.sqrt(pivot)
        order.append(j); picked[j] = True
        g = g - C_[h] ** 2
    return order


def kernel_z(cand, r, alpha):
    """z-standardise r inside the candidate set (clipped) — §11's alpha-scale fix."""
    rr = np.asarray(r, float)
    z = (rr - rr.mean()) / (rr.std() + 1e-12)
    return kernel(cand, np.clip(z, -3.0, 3.0), alpha)


def mrr_replay(past_df, window, cap, seed, variants, kfn=kernel):
    """Per-step rows with rr (reciprocal rank of best target), plus hit/ndcg/ild/retrieved."""
    rows = []
    for uid, history, blocks, audit in episodes(past_df, window, cap, seed):
        seen = set(history); h = history.copy()
        for ts, books, targets in blocks:
            if len(F) - len(seen) < K:
                audit['candidate_short_rows'] += len(books)
                new = [i for i in books if i >= 0 and i not in seen]
                h.extend(new); seen.update(new); continue
            audit['evaluated_rows'] += len(books)
            d = change(h)
            cand, r = ranked_candidates(h, seen)
            cl = cand.tolist(); cset = set(cl)
            valid = [i for i in targets if i >= 0]
            in_cand = [i for i in valid if i in cset]
            for name, pv in variants.items():
                if pv is None:
                    order = list(range(len(cl)))
                    slate = cand[:K]
                    alpha = np.nan
                else:
                    lo, hi = pv
                    alpha = hi - (hi - lo) * d
                    L = kfn(cand, r, alpha)
                    order = greedy_order(L)
                    slate = cand[np.asarray(sorted(order[:K]))]
                rr = 0.0
                if in_cand:
                    rkm = {cl[order[j]]: j + 1 for j in range(len(order))}
                    rr = max(1.0 / rkm[t] for t in in_cand)
                rows.append(dict(user=uid, ts=ts, policy=name, alpha=alpha, rr=rr,
                                 n_in_cand=len(in_cand), **measure(slate, targets, cand)))
            new = [i for i in books if i >= 0 and i not in seen]
            h.extend(new); seen.update(new)
    return pd.DataFrame(rows)


variants = {'relevance': None,
            **{f'fixed_{i}': (a, a) for i, a in enumerate(FIX_GRID)},
            **{f'dynamic_{i}': p for i, p in enumerate(DYN_GRID)}}

# ---------------- validation (all eligible users) ----------------
t = time.time()
val_df = mrr_replay(train, val, 10 ** 9, SEED + 1, variants, kernel)
log(f'validation MRR replay: {time.time()-t:.0f}s  rows={len(val_df):,}')

pv = val_df[val_df.pos > 0]
val_g = pv.groupby('policy').agg(mrr=('rr', 'mean'), mrr_cond=('rr', lambda x: x[x > 0].mean()),
                                 hit=('hit', 'mean'), ndcg=('ndcg', 'mean'))
val_g['ild'] = val_df.groupby('policy').ild.mean()
val_g['retrieved'] = pv.groupby('policy').retrieved.sum() / pv.groupby('policy').pos.sum()
log('validation (all eligible) table:\n' + val_g.round(5).to_string())
log('n steps with pos>0:', int((pv.policy == 'relevance').sum()),
    ' n in-cand targets:', int(pv[pv.policy == 'relevance'].n_in_cand.sum()))

# old objective (what §6 used) vs new objective
val_g['obj_old'] = val_g.ndcg + NS['ILD_WEIGHT'] * val_g.ild
ild_ref = float(val_g.loc['relevance', 'ild'])
val_g['ild_ok'] = val_g.ild >= ild_ref
log('old objective best:', val_g.obj_old.idxmax())
feas = val_g[val_g.ild_ok]
log('new objective (max MRR s.t. ILD >= relevance ILD) best:', feas.mrr.idxmax())
log('MRR best (unconstrained):', val_g.mrr.idxmax())

# ---------------- same with the z-scored kernel ----------------
t = time.time()
val_z = mrr_replay(train, val, 10 ** 9, SEED + 1, variants, kernel_z)
log(f'validation (z-kernel): {time.time()-t:.0f}s')
pvz = val_z[val_z.pos > 0]
val_gg = pvz.groupby('policy').agg(mrr=('rr', 'mean'), hit=('hit', 'mean'), ndcg=('ndcg', 'mean'))
val_gg['ild'] = val_z.groupby('policy').ild.mean()
val_gg['obj_old'] = val_gg.ndcg + NS['ILD_WEIGHT'] * val_gg.ild
val_gg['ild_ok'] = val_gg.ild >= ild_ref
log('validation z-kernel table:\n' + val_gg.round(5).to_string())
log('z: old-obj best', val_gg.obj_old.idxmax(), '| new-obj best', val_gg[val_gg.ild_ok].mrr.idxmax())

out = dict(val_orig=val_g.round(6).to_dict(), val_z=val_gg.round(6).to_dict(),
           ild_ref=ild_ref, n_steps=int((pv.policy == 'relevance').sum()),
           n_incand=int(pv[pv.policy == 'relevance'].n_in_cand.sum()))
json.dump(out, open(str(CACHE / 'exp_mrr_val.json'), 'w'), indent=1, default=str)
val_df.to_pickle(str(CACHE / 'val_mrr.pkl'))
val_z.to_pickle(str(CACHE / 'val_mrr_z.pkl'))
log('saved exp_mrr_val.json')
