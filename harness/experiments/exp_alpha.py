"""§11 experiment: alpha-scale normalisation.

Finding to verify:
  In the original kernel, q = exp(0.5*alpha*(r - max r)) with r = .85*rel + .15*pop
  has tiny dynamic range inside the candidate set, so the DPP quality term is nearly
  inert even at alpha=8 (mean relevance of slate only 0.23 -> 0.67).
  z-normalising r *inside the candidate set* restores a working quality knob
  (0.23 -> 0.94).

Protocol (same as main experiment): select alpha on validation, evaluate once on test.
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
F = NS['F']
train, val, test, past = NS['train'], NS['val'], NS['test'], NS['past']
SEED, VAL_USERS, TEST_USERS, B = NS['SEED'], NS['VAL_USERS'], NS['TEST_USERS'], NS['B']
FIX_GRID, DYN_GRID, ILD_WEIGHT = NS['FIX_GRID'], NS['DYN_GRID'], NS['ILD_WEIGHT']
replay = NS['replay']
orig_kernel, orig_select = NS['kernel'], NS['select']

# ---- z-scored kernel: same form, but r is standardised inside the candidate set.
def kernel_z(cand, r, alpha):
    # r を候補集合内で z 標準化し、外れ値は ±3 に clip して数値安定性を保つ
    # （clip しないと alpha=8 で q^2 < 1e-13 となり greedy が有効ピボット不足で落ちる）。
    rr = np.asarray(r, float).copy()
    z = (rr - rr.mean()) / (rr.std() + 1e-12)
    z = np.clip(z, -3.0, 3.0)
    return orig_kernel(cand, z, alpha)

variants = {**{f'fixed_{i}': (a, a) for i, a in enumerate(FIX_GRID)},
            **{f'dynamic_{i}': p for i, p in enumerate(DYN_GRID)}}

def run_val(kernel_fn, tag):
    NS['kernel'] = kernel_fn
    try:
        v, _, _ = replay(train, val, VAL_USERS, SEED + 1, variants)
    finally:
        NS['kernel'] = orig_kernel
    g = v.groupby('policy').agg(ndcg=('ndcg', 'mean'), ild=('ild', 'mean'))
    g['objective'] = g.ndcg + ILD_WEIGHT * g.ild
    # standardised composite (audit of the objective): z(ndcg) + z(ild)
    g['z_objective'] = ((g.ndcg - g.ndcg.mean()) / (g.ndcg.std() + 1e-12)
                        + (g.ild - g.ild.mean()) / (g.ild.std() + 1e-12))
    log(f'--- validation, kernel={tag} ---')
    log(g.round(6).to_string())
    best_obj = g.objective.idxmax()
    best_z = g.z_objective.idxmax()
    log(f'best by objective={best_obj}  best by z_objective={best_z}')
    return g, best_obj, best_z, v

g_orig, b_orig, bz_orig, v_orig = run_val(orig_kernel, 'orig')
g_z, b_z, bz_z, v_z = run_val(kernel_z, 'zscore')

# ---- test: once, for relevance + the two selected policies
sel = {'relevance': None,
       f'orig_{b_orig}': variants[b_orig],
       f'z_{b_z}': variants[b_z]}
log('test variants:', list(sel))

NS['kernel'] = orig_kernel
res_orig, cov_orig, audit_o = replay(past, test, TEST_USERS, SEED + 2,
                                     {'relevance': None, f'orig_{b_orig}': variants[b_orig]})
NS['kernel'] = kernel_z
try:
    res_z, cov_z, audit_z = replay(past, test, TEST_USERS, SEED + 2,
                                   {f'z_{b_z}': variants[b_z]})
finally:
    NS['kernel'] = orig_kernel

def sm(df, name):
    p = df[df.pos > 0]
    return dict(policy=name, users=df.user.nunique(), steps=len(df), n_pos=len(p),
                hits=int(p.hits.sum()), hit=float(p.hit.mean()), ndcg=float(p.ndcg.mean()),
                ild=float(df.ild.mean()),
                retrieved=float(p.retrieved.sum() / p.pos.sum()),
                alpha_mean=float(df.alpha.mean()) if df.alpha.notna().any() else np.nan)

res_all = pd.concat([res_orig, res_z], ignore_index=True)
tab = pd.DataFrame([sm(res_orig[res_orig.policy == 'relevance'], 'relevance'),
                    sm(res_orig[res_orig.policy == f'orig_{b_orig}'], f'orig_{b_orig}'),
                    sm(res_z[res_z.policy == f'z_{b_z}'], f'z_{b_z}')])
log('--- TEST (1500 users) ---')
log(tab.round(5).to_string(index=False))

# paired bootstrap: z-policy vs relevance (user clustered) for hit / ndcg / ild
def paired(df, a, b, col, rng=None, Bn=B, seed=SEED + 31):
    d = df[df.pos > 0] if col != 'ild' else df
    w = d.pivot_table(index=['user', 'ts'], columns='policy', values=col, aggfunc='first')
    if a not in w or b not in w:
        return None
    w = w[[a, b]].dropna()
    g = w.groupby(level='user').agg(['sum', 'count'])
    ds = (g[(b, 'sum')] - g[(a, 'sum')]).to_numpy(float)
    cnt = g[(b, 'count')].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(ds), size=(Bn, len(ds)))
    draws = ds[idx].sum(1) / cnt[idx].sum(1)
    return dict(diff=float(w[b].mean() - w[a].mean()),
                lo=float(np.quantile(draws, .025)), hi=float(np.quantile(draws, .975)))

log('paired bootstrap z vs relevance:')
for col in ('hit', 'ndcg', 'ild'):
    log(' ', col, {k: round(v, 5) for k, v in paired(res_all, 'relevance', f'z_{b_z}', col).items()})

out = dict(val_orig=g_orig.round(6).to_dict(),
           val_z=g_z.round(6).to_dict(),
           best_orig=b_orig, best_z=b_z, bestz_by_zobj=(bz_orig, bz_z),
           test=tab.round(6).to_dict('records'))
json.dump(out, open(str(CACHE / 'exp_alpha.json'), 'w'), indent=1, default=str)
res_all.to_pickle(str(CACHE / 'res_alpha.pkl'))
log('saved exp_alpha.json')
