"""§10 experiments: ceiling, recency-decay grid (val), clustered bootstrap (test),
full-cohort evaluation, power analysis.
"""
import sys
from pathlib import Path
import json, time, itertools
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
VAL_USERS, TEST_USERS = NS['VAL_USERS'], NS['TEST_USERS']
B = NS['B']

# ------------------------------------------------------------------ ceiling
vc = train.parent_asin.value_counts()
high_test = test[test.rating >= POS]
ceil_rows = []
for cap in (30000, 60000, 100000, 200000, 400000):
    keep = set(vc.index[:cap])
    ceil_rows.append(dict(cap=cap,
                          train_rows_cover=float(vc.iloc[:cap].sum() / vc.sum()),
                          test_high_cover=float(high_test.parent_asin.isin(keep).mean())))
ceil_df = pd.DataFrame(ceil_rows)
log('CEILING\n' + ceil_df.round(4).to_string())

# ------------------------------------------------------------------ scorers
def pop_debias(history_len=None):
    return pop

def score_of(history, kind, tau=5.0, w=0.85):
    H = np.asarray(history[-20:])
    if len(H) == 0:
        return pop.copy()
    if kind == 'mean':
        p = unit(F[H].mean(0))
    elif kind == 'decay':
        ww = np.exp(-(len(H) - 1 - np.arange(len(H))) / tau)
        p = unit((F[H] * ww[:, None]).sum(0))
    elif kind == 'last1':
        p = F[history[-1]]
    return w * (1 + F @ p) / 2 + (1 - w) * pop

def top_ids(r, seen, cap):
    s = np.asarray(r, np.float64).copy()
    if len(seen): s[np.fromiter(seen, dtype=int)] = -np.inf
    finite = np.flatnonzero(np.isfinite(s)); n = min(cap, len(finite))
    if not n: return np.array([], dtype=int)
    sc = s[finite]; cut = np.partition(sc, len(sc) - n)[len(sc) - n]
    above = finite[sc > cut]; ties = finite[sc == cut][:n - len(above)]
    cand = np.r_[above, ties]
    return cand[np.lexsort((cand, -s[cand]))]

def recall_at(ep_iter, variants, cap=M, C=None):
    """variants: dict name -> callable(history)->scores. Returns per-target records."""
    recs = []
    for uid, history, blocks, audit in ep_iter:
        seen = set(history); h = history.copy()
        for ts, books, targets in blocks:
            if len(F) - len(seen) < K:
                audit['candidate_short_rows'] += len(books)
                new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new); continue
            audit['evaluated_rows'] += len(books)
            evt = [i for i in targets if i >= 0]
            if evt:
                tops = {nm: set(top_ids(fn(h), seen, cap).tolist()) for nm, fn in variants.items()}
                for t in evt:
                    recs.append(dict(user=uid, target=int(t),
                                     **{nm: int(t in tops[nm]) for nm in variants}))
            new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new)
    return pd.DataFrame(recs)

# ------------------------------------------------------------------ val grid
variants_val = {'baseline': lambda h: score_of(h, 'mean', w=.85)}
for tau in (3, 5, 7, 10, 15):
    variants_val[f'decay_t{tau}'] = (lambda tau: lambda h: score_of(h, 'decay', tau=tau, w=.85))(tau)
for w in (0.5, 0.7, 1.0):
    variants_val[f'decay_t5_w{w}'] = (lambda w: lambda h: score_of(h, 'decay', tau=5, w=w))(w)
variants_val['last1'] = lambda h: score_of(h, 'last1', w=.85)

val_rec = recall_at(episodes(train, val, VAL_USERS, SEED + 1), variants_val)
val_recall = val_rec.drop(columns=['user', 'target']).mean().sort_values(ascending=False)
log('VAL recall@100 (n=%d):\n' % len(val_rec) + val_recall.round(5).to_string())

best_name = val_recall.index[0]
log('BEST by val:', best_name)

# ------------------------------------------------------------------ test + bootstrap
variants_test = {'baseline': variants_val['baseline'], 'best': variants_val[best_name]}
test_rec = recall_at(episodes(past, test, TEST_USERS, SEED + 2), variants_test)
log('TEST recall@100 (n=%d):' % len(test_rec),
    {c: round(float(test_rec[c].mean()), 5) for c in variants_test})

def cluster_boot(rec, a, b, rng, B=B):
    d = rec.groupby('user')[[a, b]].agg(['sum', 'count'])
    delta_sum = (d[(b, 'sum')] - d[(a, 'sum')]).to_numpy(float)
    delta_cnt = d[(b, 'count')].to_numpy(float)
    idx = rng.integers(len(delta_sum), size=(B, len(delta_sum)))
    draws = delta_sum[idx].sum(1) / delta_cnt[idx].sum(1)
    return dict(diff=float(rec[b].mean() - rec[a].mean()),
                lo=float(np.quantile(draws, .025)), hi=float(np.quantile(draws, .975)),
                p_two=float(2 * min((draws <= 0).mean(), (draws >= 0).mean())))

rng = np.random.default_rng(SEED + 11)
boot_test = cluster_boot(test_rec, 'baseline', 'best', rng)
log('TEST bootstrap (best - baseline):', {k: round(v, 5) for k, v in boot_test.items()})

# ------------------------------------------------------------------ full cohort (power)
elig = int(NS['test_audit']['eligible_users'])
full_rec = recall_at(episodes(past, test, elig, SEED + 2), variants_test)
log('FULL-COHORT test recall@100 (n=%d):' % len(full_rec),
    {c: round(float(full_rec[c].mean()), 5) for c in variants_test})
boot_full = cluster_boot(full_rec, 'baseline', 'best', rng)
log('FULL bootstrap (best - baseline):', {k: round(v, 5) for k, v in boot_full.items()})

# ------------------------------------------------------------------ power analysis
from math import exp as _exp, factorial
def binom_power(n, p0, p1, alpha=0.05):
    # one-sided: reject if X > c, c = smallest k with P(X>=k | p0) <= alpha
    from scipy.stats import binom
    c = binom.isf(alpha, n, p0)  # critical value (upper tail)
    k = int(np.floor(c)) + 1
    return float(1 - binom.cdf(k - 1, n, p1)), k

import scipy.stats as st
s_rel = NS['summary'][NS['summary'].policy == 'relevance'].iloc[0]
n_cand = int(s_rel.positive_reviews * s_rel.target_in_candidates)
p0 = K / M
pow_double, k = binom_power(n_cand, p0, 2 * p0)
# required n for 80% power to detect doubling
n_req = None
for n in range(10, 5000):
    pw, _ = binom_power(n, p0, 2 * p0)
    if pw >= 0.8:
        n_req = n; break
log(f'POWER: n_cand={n_cand}, p0={p0}, critical k={k}, power(double)={pow_double:.3f}, '
    f'n required for 80%% power={n_req}')

out = dict(ceiling=ceil_df.to_dict('records'),
           val_recall=val_recall.round(6).to_dict(),
           best_name=best_name,
           test_recall={c: float(test_rec[c].mean()) for c in variants_test},
           test_n=int(len(test_rec)),
           full_recall={c: float(full_rec[c].mean()) for c in variants_test},
           full_n=int(len(full_rec)),
           boot_test=boot_test, boot_full=boot_full,
           power=dict(n_cand=n_cand, p0=p0, critical=int(k), power_double=pow_double, n_required=n_req))
json.dump(out, open(str(CACHE / 'exp_audit.json'), 'w'), indent=1)
np.save(str(CACHE / 'test_rec.npy'), test_rec.to_records(index=False))
np.save(str(CACHE / 'full_rec.npy'), full_rec.to_records(index=False))
val_rec.to_csv(str(CACHE / 'val_rec.csv'), index=False)
log('saved exp_audit.json')
