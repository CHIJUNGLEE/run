"""Shared helpers for §13 (MRR-based validation objective redesign).

Definitions
-----------
greedy_order(L) : full greedy MAP ordering of a DPP kernel L (determinant-ratio pivots)
kernel_z        : §11's in-candidate z-standardised relevance (clipped +-3)
mrr_replay      : replay that records RR(step) = 1 / rank(best valid target in the
                  M-candidate list), 0 if no target is in the candidates
"""
import numpy as np
import pandas as pd


def greedy_order(L):
    """Full greedy MAP ordering of a DPP kernel L (determinant-ratio pivots)."""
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
        order.append(j)
        picked[j] = True
        g = g - C_[h] ** 2
    return order


def kernel_z(kernel, cand, r, alpha):
    """z-standardise the relevance inside the candidate set (clipped +-3), then build L."""
    rr = np.asarray(r, float)
    z = (rr - rr.mean()) / (rr.std() + 1e-12)
    return kernel(cand, np.clip(z, -3.0, 3.0), alpha)


def mrr_replay(NS, past_df, window, cap, seed, variants, kfn=None):
    """Replay with per-step reciprocal rank for every policy.

    variants: {name: None} for the raw candidate order (relevance),
              {name: (lo, hi)} for a DPP policy on the plain kernel,
              {name: ('z', lo, hi)} for a DPP policy on the z-standardised kernel.
    """
    F, K = NS['F'], NS['K']
    episodes = NS['episodes']
    ranked_candidates = NS['ranked_candidates']
    change = NS['change']
    kernel = NS['kernel']
    measure = NS['measure']
    kfn = kernel if kfn is None else kfn

    rows = []
    for uid, history, blocks, audit in episodes(past_df, window, cap, seed):
        seen = set(history)
        h = history.copy()
        for ts, books, targets in blocks:
            if len(F) - len(seen) < K:
                audit['candidate_short_rows'] += len(books)
                new = [i for i in books if i >= 0 and i not in seen]
                h.extend(new)
                seen.update(new)
                continue
            audit['evaluated_rows'] += len(books)
            d = change(h)
            cand, r = ranked_candidates(h, seen)
            cl = cand.tolist()
            cset = set(cl)
            valid = [i for i in targets if i >= 0]
            in_cand = [i for i in valid if i in cset]
            for name, pv in variants.items():
                if pv is None:
                    order = list(range(len(cl)))
                    slate = cand[:K]
                    alpha = np.nan
                else:
                    if pv[0] == 'z':
                        _, lo, hi = pv
                        L = kernel_z(kernel, cand, r, hi - (hi - lo) * d)
                    else:
                        lo, hi = pv[0], pv[1]
                        L = kfn(cand, r, hi - (hi - lo) * d)
                    alpha = hi - (hi - lo) * d
                    order = greedy_order(L)
                    slate = cand[np.asarray(sorted(order[:K]))]
                rr = 0.0
                if in_cand:
                    rkm = {cl[order[j]]: j + 1 for j in range(len(order))}
                    rr = max(1.0 / rkm[t] for t in in_cand)
                rows.append(dict(user=uid, ts=ts, policy=name, alpha=alpha, rr=rr,
                                 n_in_cand=len(in_cand),
                                 **measure(slate, targets, cand)))
            new = [i for i in books if i >= 0 and i not in seen]
            h.extend(new)
            seen.update(new)
    return pd.DataFrame(rows)


def summarise(df, ild_weight=None):
    """Policy table: MRR, conditional MRR, reach, hit, ndcg, ILD."""
    pv = df[df.pos > 0]
    g = pv.groupby('policy').agg(mrr=('rr', 'mean'),
                                 mrr_cond=('rr', lambda x: x[x > 0].mean() if (x > 0).any() else np.nan),
                                 reach=('n_in_cand', lambda x: (x > 0).mean()),
                                 hit=('hit', 'mean'), ndcg=('ndcg', 'mean'),
                                 n_pos=('rr', 'size'), n_incand=('n_in_cand', 'sum'))
    g['ild'] = df.groupby('policy').ild.mean()
    if ild_weight is not None:
        g['obj_old'] = g.ndcg + ild_weight * g.ild
    return g


def cluster_boot(df, a, b, col='rr', Bn=1000, seed=0):
    """User-clustered paired bootstrap of mean(df[b]) - mean(df[a]) over positive steps."""
    A = df[df.policy == a][['user', 'ts', 'pos', col]]
    Bd = df[df.policy == b][['user', 'ts', 'pos', col]]
    j = A.merge(Bd, on=['user', 'ts'], suffixes=('_a', '_b'))
    j = j[j.pos_a > 0]
    g = j.groupby('user')[[col + '_a', col + '_b']].agg(['sum', 'count'])
    ds = (g[(col + '_b', 'sum')] - g[(col + '_a', 'sum')]).to_numpy(float).ravel()
    cnt = g[(col + '_b', 'count')].to_numpy(float).ravel()
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(ds), size=(Bn, len(ds)))
    draws = ds[idx].sum(1) / cnt[idx].sum(1)
    return dict(a=float(j[col + '_a'].mean()), b=float(j[col + '_b'].mean()),
                diff=float(j[col + '_b'].mean() - j[col + '_a'].mean()),
                lo=float(np.quantile(draws, .025)), hi=float(np.quantile(draws, .975)),
                p=float(2 * min((draws <= 0).mean(), (draws >= 0).mean())))
