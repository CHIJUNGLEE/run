"""Diagnostics: statistical power, conditional selection-stage analysis,
and candidate-scoring variants for recall@M.  Uses cached artifacts only.
"""
import sys
from pathlib import Path
import json, time, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from harness.core.context import load_context

t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.1f}s]', *a, flush=True)

NS = load_context()
F, pop, ix = NS['F'], NS['pop'], NS['ix']
train, val, test, past = NS['train'], NS['val'], NS['test'], NS['past']
POS, K, M, SEED = NS['POS'], NS['K'], NS['M'], NS['SEED']
episodes = NS['episodes']
ranked_candidates = NS['ranked_candidates']
summary = NS['summary']

def unit(x): return x / max(float(np.linalg.norm(x)), 1e-12)

# ---------- 1. Power analysis on the published test summary ----------
s_rel = summary[summary.policy == 'relevance'].iloc[0]
n_pos = int(s_rel.positive_steps)
n_cat = int(s_rel.positive_reviews * s_rel.target_in_catalog)
n_cand = int(s_rel.positive_reviews * s_rel.target_in_candidates)
p_chance = K / M
exp = n_cand * p_chance
obs = {row.policy: int(row.hits) for _, row in summary.iterrows()}
from math import exp as _exp, factorial
from harness.core.paths import CACHE
def p_ge(k, lam):
    return 1 - sum(_exp(-lam) * lam**j / factorial(j) for j in range(k))
P = {pol: p_ge(h, exp) for pol, h in obs.items()}
log('=== 1. POWER ===')
log(f'pos steps={n_pos}, catalog-present={n_cat}, in-candidates={n_cand}')
log(f'chance Hit@2 expectation = {exp:.2f}; observed = {obs}')
log('P(X>=obs | chance) =', {k: round(v, 3) for k, v in P.items()})

# ---------- 2. Validation objective decomposition ----------
grid = NS['grid'].copy()
grid['ild_term'] = 0.02 * grid.ild
grid['ild_share'] = grid.ild_term / (grid.ndcg + grid.ild_term).clip(lower=1e-12)
log('=== 2. VALIDATION OBJECTIVE ===')
log('ILD share of objective: mean=%.4f  min=%.4f' % (grid.ild_share.mean(), grid.ild_share.min()))
log('selected: fixed=%s dynamic=%s' % (NS['params']['fixed'], NS['params']['dynamic']))

# ---------- 3. Conditional selection-stage analysis ----------
def rank_in_candidates(r, seen, target):
    s = np.asarray(r, dtype=np.float64).copy()
    if seen: s[np.fromiter(seen, dtype=int)] = -np.inf
    finite = np.flatnonzero(np.isfinite(s)); n = min(M, len(finite))
    if not n: return None
    sc = s[finite]; cut = np.partition(sc, len(sc)-n)[len(sc)-n]
    above = finite[sc > cut]; ties = finite[sc == cut][:n-len(above)]
    cand = np.r_[above, ties]; cand = cand[np.lexsort((cand, -s[cand]))]
    w = np.where(cand == target)[0]
    return int(w[0]) if len(w) else None

def heuristic_scores(history):
    p = unit(F[history[-20:]].mean(axis=0)) if history else np.zeros(F.shape[1])
    return .85*(1+F@p)/2 + .15*pop

ranks, n_targets, n_in_cand = [], 0, 0
CAP = int(NS['test_audit']['eligible_users'])   # use ALL eligible test users (power boost)
n_eval_steps = 0
for uid, history, blocks, audit in episodes(past, test, CAP, SEED + 2):
    seen = set(history); h = history.copy()
    for ts, books, targets in blocks:
        if len(F) - len(seen) < K:
            new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new); continue
        audit['evaluated_rows'] += len(books)
        n_eval_steps += 1
        evt = [i for i in targets if i >= 0]
        if evt:
            r = heuristic_scores(h)
            for t in evt:
                n_targets += 1
                rk = rank_in_candidates(r, seen, t)
                if rk is not None:
                    n_in_cand += 1; ranks.append(rk)
        new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new)

ranks = np.array(ranks)
log('=== 3. SELECTION STAGE (all eligible users) ===')
log(f'eval steps={n_eval_steps}, targets={n_targets}, in-candidates={n_in_cand} ({n_in_cand/n_targets:.4f})')
log(f'oracle Hit@2 on in-cand steps = 1.0 (={n_in_cand} steps); relevance-policy Hit@2 = '
    f'{float((ranks<2).mean()):.4f} ({int((ranks<2).sum())}/{len(ranks)})')
log('rank quantiles of target within candidate list:', np.quantile(ranks, [.1,.25,.5,.75,.9]).astype(int).tolist())
log(f'fraction rank<K=2: {float((ranks<K).mean()):.4f}; rank<10: {float((ranks<10).mean()):.4f}')

# ---------- 4. Candidate-scoring variants (recall@100) ----------
def score_variants(history):
    H = np.asarray(history[-20:])
    out = {}
    p = unit(F[H].mean(axis=0)) if len(H) else np.zeros(F.shape[1])
    out['baseline'] = .85*(1+F@p)/2 + .15*pop
    out['cos_only'] = (1+F@p)/2
    out['pop_only'] = pop
    out['last1'] = (1+F @ F[history[-1]])/2 if history else pop
    for tau in (5, 10):
        w = np.exp(-(len(H)-1-np.arange(len(H)))/tau); w/=w.sum()
        pw = unit((F[H]*w[:,None]).sum(0)) if len(H) else np.zeros(F.shape[1])
        out[f'recency_tau{tau}'] = .85*(1+F@pw)/2 + .15*pop
    out['mean5'] = .85*(1+F@(unit(F[H[-5:]].mean(0)) if len(H) else np.zeros(F.shape[1])))/2 + .15*pop
    return out

def eval_recall(ep_iter, cap=1500):
    hit = {}; n = 0
    for uid, history, blocks, audit in ep_iter:
        seen = set(history); h = history.copy()
        for ts, books, targets in blocks:
            if len(F) - len(seen) < K:
                new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new); continue
            audit['evaluated_rows'] += len(books)
            evt = [i for i in targets if i >= 0]
            if evt:
                sv = score_variants(h)
                for name, r in sv.items():
                    s = np.asarray(r, np.float64).copy()
                    if seen: s[np.fromiter(seen, dtype=int)] = -np.inf
                    finite = np.flatnonzero(np.isfinite(s)); nn = min(M, len(finite))
                    sc = s[finite]; cut = np.partition(sc, len(sc)-nn)[len(sc)-nn]
                    above = finite[sc > cut]; ties = finite[sc == cut][:nn-len(above)]
                    cand = set(np.r_[above, ties].tolist())
                    for t in evt:
                        n += 0  # counted once below
                for t in evt:
                    n += 1
                    for name, r in sv.items():
                        s = np.asarray(r, np.float64).copy()
                        if seen: s[np.fromiter(seen, dtype=int)] = -np.inf
                        finite = np.flatnonzero(np.isfinite(s)); nn = min(M, len(finite))
                        sc = s[finite]; cut = np.partition(sc, len(sc)-nn)[len(sc)-nn]
                        above = finite[sc > cut]; ties = finite[sc == cut][:nn-len(above)]
                        if t in set(np.r_[above, ties].tolist()):
                            hit[name] = hit.get(name, 0) + 1
            new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new)
    return {k: v / n for k, v in hit.items()}, n

# test (1500 sampled, same as notebook) and val (500)
rec_test, n_test = eval_recall(episodes(past, test, NS['TEST_USERS'], SEED + 2))
rec_val, n_val = eval_recall(episodes(train, val, NS['VAL_USERS'], SEED + 1))
log('=== 4. SCORING VARIANTS (recall@100) ===')
log('TEST n=%d:' % n_test, {k: round(v, 5) for k, v in sorted(rec_test.items(), key=lambda x: -x[1])})
log('VAL  n=%d:' % n_val, {k: round(v, 5) for k, v in sorted(rec_val.items(), key=lambda x: -x[1])})

out = dict(n_pos=n_pos, n_cat=n_cat, n_cand=n_cand, chance_exp=exp, obs=obs, p_ge=P,
           ild_share_mean=float(grid.ild_share.mean()),
           n_targets_all=n_targets, n_in_cand_all=n_in_cand,
           rank_q=np.quantile(ranks, [.1,.25,.5,.75,.9]).tolist(),
           rank_lt_k=float((ranks<K).mean()),
           rec_test=rec_test, rec_val=rec_val, n_test=n_test, n_val=n_val)
json.dump(out, open(str(CACHE / 'diag_power.json'), 'w'), indent=1, default=str)
log('saved diag_power.json')
