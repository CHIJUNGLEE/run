"""§10 follow-up:
 A. recall(C) curves: baseline vs recency-decay (tau=3), full-cohort test + val
 B. rank-based (higher-power) selection-stage metrics
 C. matched replay: does the recall gain translate into Hit@2 / NDCG@2?
 D. power comparison: Hit@2 vs rank metric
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
F, pop, ix = NS['F'], NS['pop'], NS['ix']
train, val, test, past = NS['train'], NS['val'], NS['test'], NS['past']
POS, K, M, SEED = NS['POS'], NS['K'], NS['M'], NS['SEED']
episodes, unit = NS['episodes'], NS['unit']
VAL_USERS, TEST_USERS, B = NS['VAL_USERS'], NS['TEST_USERS'], NS['B']
replay = NS['replay']

TAU = 3.0

def profile(history, kind):
    H = np.asarray(history[-20:])
    if len(H) == 0:
        return np.zeros(F.shape[1])
    if kind in ('mean', 'baseline'):
        return unit(F[H].mean(0))
    ww = np.exp(-(len(H) - 1 - np.arange(len(H))) / TAU)
    return unit((F[H] * ww[:, None]).sum(0))

def scores(history, kind):
    return .85 * (1 + F @ profile(history, kind)) / 2 + .15 * pop

def top_ids(r, seen, cap):
    s = np.asarray(r, np.float64).copy()
    if len(seen): s[np.fromiter(seen, dtype=int)] = -np.inf
    finite = np.flatnonzero(np.isfinite(s)); n = min(cap, len(finite))
    if not n: return np.array([], dtype=int)
    sc = s[finite]; cut = np.partition(sc, len(sc) - n)[len(sc) - n]
    above = finite[sc > cut]; ties = finite[sc == cut][:n - len(above)]
    cand = np.r_[above, ties]
    return cand[np.lexsort((cand, -s[cand]))]

# ---------------- A + B: recall(C) curves and rank metrics
Cs = [c for c in (50, 100, 200, 500) if c <= len(F)]
rec_c = {k: {c: 0 for c in Cs} for k in ('baseline', 'decay')}
rank_recs = []
n_t = 0
elig = int(NS['test_audit']['eligible_users'])
with_cands = 0
for uid, history, blocks, audit in episodes(past, test, elig, SEED + 2):
    seen = set(history); h = history.copy()
    for ts, books, targets in blocks:
        if len(F) - len(seen) < K:
            audit['candidate_short_rows'] += len(books)
            new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new); continue
        audit['evaluated_rows'] += len(books)
        evt = [i for i in targets if i >= 0]
        if evt:
            topl = {k: top_ids(scores(h, k), seen, max(Cs)) for k in ('baseline', 'decay')}
            for t in evt:
                n_t += 1
                for k in ('baseline', 'decay'):
                    w = np.where(topl[k] == t)[0]
                    if len(w):
                        rk = int(w[0]); with_cands += 0
                        for c in Cs:
                            if rk < c: rec_c[k][c] += 1
                # rank records (only if in top max(Cs) for either)
                rkw = {}
                for k in ('baseline', 'decay'):
                    w = np.where(topl[k] == t)[0]
                    rkw[k] = int(w[0]) if len(w) else -1
                if rkw['baseline'] >= 0 or rkw['decay'] >= 0:
                    rank_recs.append(dict(user=uid, baseline=rkw['baseline'], decay=rkw['decay']))
        new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new)

log(f'full-cohort test: n_targets={n_t}, in top-{max(Cs)} of either scorer={len(rank_recs)}')
curve = pd.DataFrame([dict(C=c, baseline=rec_c['baseline'][c] / n_t, decay=rec_c['decay'][c] / n_t)
                      for c in Cs])
log('recall(C) curve (full cohort):\n' + curve.round(5).to_string(index=False))
rdf = pd.DataFrame(rank_recs)
both = rdf[(rdf.baseline >= 0) & (rdf.decay >= 0)]
log('in-candidate for BOTH scorers:', len(both))
for k in ('baseline', 'decay'):
    v = both[k].to_numpy(float)
    log(f'  {k}: MRR={np.mean(1/(v+1)):.4f}  median_rank={np.median(v):.0f}  '
        f'frac_rank<2={(v<2).mean():.4f}  frac_rank<10={(v<10).mean():.4f}')

# ---------------- C: matched replay (existing params)
params = NS['params']
res_base = NS['result']
orig_rc = NS['ranked_candidates']

def make_rc(kind):
    def rc(history, seen, extra=()):
        r = scores(history, kind)
        blocked = set(seen) | set(extra)
        cand = top_ids(r, blocked, M)
        return cand, r[cand]
    return rc

try:
    NS['ranked_candidates'] = make_rc('decay')
    res_decay, cov_decay, audit_decay = replay(past, test, TEST_USERS, SEED + 2, params)
finally:
    NS['ranked_candidates'] = orig_rc

log('replay done. policies:', list(res_decay.policy.unique()))
for nm, df in (('baseline', res_base), ('decay', res_decay)):
    p = df[df.pos > 0]
    log(f'{nm}: hit_rate={p.hit.mean():.5f} ndcg={p.ndcg.mean():.5f} hits={int(p.hits.sum())} '
        f'n_pos={len(p)} retrieved={p.retrieved.sum()/p.pos.sum():.4f}')

# paired bootstrap on hit / ndcg (user-clustered) between the two candidate generators
def paired(dfA, dfB, col='hit'):
    a = dfA[dfA.pos > 0][['user', 'ts', col]].rename(columns={col: 'a'})
    b = dfB[dfB.pos > 0][['user', 'ts', col]].rename(columns={col: 'b'})
    j = a.merge(b, on=['user', 'ts'])
    d = j.groupby('user')[['a', 'b']].agg(['sum', 'count'])
    delta = (d[('b', 'sum')] - d[('a', 'sum')]).to_numpy(float)
    cnt = d[('b', 'count')].to_numpy(float)
    rng = np.random.default_rng(SEED + 21)
    idx = rng.integers(len(delta), size=(B, len(delta)))
    draws = delta[idx].sum(1) / cnt[idx].sum(1)
    return dict(diff=float(j.b.mean() - j.a.mean()),
                lo=float(np.quantile(draws, .025)), hi=float(np.quantile(draws, .975)))

log('matched replay paired bootstrap hit:', paired(res_base, res_decay, 'hit'))
log('matched replay paired bootstrap ndcg:', paired(res_base, res_decay, 'ndcg'))

out = dict(curve=curve.to_dict('records'), n_targets=n_t,
           n_both=int(len(both)),
           mrr={k: float(np.mean(1/(both[k].to_numpy(float)+1))) for k in ('baseline', 'decay')},
           med_rank={k: float(np.median(both[k])) for k in ('baseline', 'decay')},
           frac_lt2={k: float((both[k] < 2).mean()) for k in ('baseline', 'decay')},
           frac_lt10={k: float((both[k] < 10).mean()) for k in ('baseline', 'decay')},
           replay=dict(
               baseline=dict(hit=float(res_base[res_base.pos > 0].hit.mean()),
                             ndcg=float(res_base[res_base.pos > 0].ndcg.mean()),
                             hits=int(res_base[res_base.pos > 0].hits.sum()),
                             retrieved=float(res_base[res_base.pos > 0].retrieved.sum() / res_base[res_base.pos > 0].pos.sum())),
               decay=dict(hit=float(res_decay[res_decay.pos > 0].hit.mean()),
                          ndcg=float(res_decay[res_decay.pos > 0].ndcg.mean()),
                          hits=int(res_decay[res_decay.pos > 0].hits.sum()),
                          retrieved=float(res_decay[res_decay.pos > 0].retrieved.sum() / res_decay[res_decay.pos > 0].pos.sum())),
               boot_hit=paired(res_base, res_decay, 'hit'),
               boot_ndcg=paired(res_base, res_decay, 'ndcg')))
json.dump(out, open(str(CACHE / 'exp_final.json'), 'w'), indent=1, default=str)
res_decay.to_pickle(str(CACHE / 'res_decay.pkl'))
log('saved exp_final.json')
