"""論文図表が使う数値を 1 ファイルに集約する（`harness/cache/fig_data.json`）。

図（§15）はこの JSON だけを読む → 描画コードは軽く、再現は完全に決定論的。
入力は既存キャッシュのみ（base.pkl, exp_*.json, test_mrr_full.pkl）。再学習はしない。
"""
import sys, json, time
from math import exp as _exp, factorial
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.core.context import load_context
from harness.core.paths import CACHE
from scipy.stats import binomtest

t0 = time.time()
NS = load_context()
K, M, ILD_WEIGHT, SEED = NS['K'], NS['M'], NS['ILD_WEIGHT'], NS['SEED']
past, test = NS['past'], NS['test']
grid = NS['grid'].copy()

def _j(name):
    return json.loads((CACHE / name).read_text())

# ---- 1. 検定力（§10.1） -----------------------------------------------------
dp = _j('diag_power.json')
n_cand, p0 = int(dp['n_cand']), K / M
def _power(n, p1, alpha=0.05):
    k = int(np.floor(__import__('scipy.stats', fromlist=['binom']).binom.isf(alpha, n, p0))) + 1
    return float(1 - __import__('scipy.stats', fromlist=['binom']).binom.cdf(k - 1, n, p1))
ns_curve = list(range(5, 501, 5))
power_curve = [round(_power(n, 2 * p0), 4) for n in ns_curve]
power = dict(p0=p0, n_cand=n_cand, power_at_ncand=round(_power(n_cand, 2 * p0), 4),
             n_required=next(n for n in range(10, 5000) if _power(n, 2 * p0) >= 0.8),
             ns=ns_curve, power=power_curve)

# ---- 2. 検証目的の内訳（§10.2） --------------------------------------------
g = grid.copy()
g['ild_term'] = ILD_WEIGHT * g.ild
g['ild_share'] = g.ild_term / (g.ndcg + g.ild_term).clip(lower=1e-12)
ild_share = dict(policy=list(g.index), share=[round(float(v), 4) for v in g.ild_share],
                 mean=round(float(g.ild_share.mean()), 4), min=round(float(g.ild_share.min()), 4))
grid_terms = dict(policy=list(g.index),
                  ndcg=[float(v) for v in g.ndcg],
                  ild=[float(v) for v in g.ild],
                  ild_term=[float(v) for v in g.ild_term],
                  obj=[float(v) for v in g.objective])

# ---- 3. alpha スケール（§11.1） --------------------------------------------
sw = _j('exp_alpha_sweep.json')['sweep']
alphas = sorted({float(k.split('_')[1]) for k in sw})
alpha_scale = {'alphas': alphas,
               'orig': [sw[f'orig_{a}']['mean_r'] for a in alphas],
               'zscore': [sw[f'zscore_{a}']['mean_r'] for a in alphas],
               'orig_ild': [sw[f'orig_{a}']['ild'] for a in alphas],
               'zscore_ild': [sw[f'zscore_{a}']['ild'] for a in alphas],
               'n_steps': _j('exp_alpha_sweep.json')['n_steps']}

# ---- 4. 検証フロンティア（§13.3） -----------------------------------------
v = _j('exp_mrr_val.json')
reach_val = v['val_orig']['mrr']['relevance'] / v['val_orig']['mrr_cond']['relevance']
frontier = []
for name in v['val_orig']['mrr']:
    frontier.append(dict(scale='orig', policy=name, mrr=v['val_orig']['mrr'][name],
                         mrr_cond=v['val_orig']['mrr_cond'][name],
                         ild=v['val_orig']['ild'][name], obj=v['val_orig']['obj_old'][name]))
for name in v['val_z']['mrr']:
    frontier.append(dict(scale='z', policy=name, mrr=v['val_z']['mrr'][name],
                         mrr_cond=v['val_z']['mrr'][name] / reach_val,
                         ild=v['val_z']['ild'][name], obj=v['val_z']['obj_old'][name]))
EPS = 0.01
ref = v['val_orig']['mrr_cond']['relevance']
frontier_meta = dict(reach=reach_val, eps=EPS, ref_mrr_cond=ref, thresh=ref * (1 - EPS),
                     ild_ref=v['ild_ref'], n_steps=v['n_steps'], n_incand=v['n_incand'],
                     pick_old='fixed_0', pick_new='z_fixed_1',
                     feasible_z=[f['policy'] for f in frontier
                                 if f['scale'] == 'z' and f['mrr_cond'] >= ref * (1 - EPS)],
                     feasible_orig=[f['policy'] for f in frontier
                                    if f['scale'] == 'orig' and f['mrr_cond'] >= ref * (1 - EPS)])

# ---- 5. テスト結果（§13.4）と符号検定（§13.5） -----------------------------
te = _j('exp_mrr_test.json')
tef = te['test_full']
df = pd.read_pickle(str(CACHE / 'test_mrr_full.pkl'))
pols = ['relevance', 'fixed_0', 'dynamic_0_2', 'z_fixed_1', 'z_fixed_2']
test_table = dict(policy=pols,
                  mrr=[tef['mrr'][p] for p in pols],
                  mrr_cond=[tef['mrr_cond'][p] for p in pols],
                  hit=[tef['hit'][p] for p in pols],
                  ild=[tef['ild'][p] for p in pols],
                  n_pos=tef['n_pos'][pols[0]], n_incand=tef['n_incand'][pols[0]])

w = df[df.pos > 0].pivot_table(index=['user', 'ts'], columns='policy', values='rr')
sign = {}
for a_, b_ in (('relevance', 'fixed_0'), ('fixed_0', 'z_fixed_1')):
    d = (w[b_] - w[a_]).dropna()
    bt, wt = int((d > 0).sum()), int((d < 0).sum())
    sign[f'{a_}->{b_}'] = dict(better=bt, worse=wt, tie=int((d == 0).sum()),
                               p=float(binomtest(bt, bt + wt, 0.5).pvalue))
# 中央順位（候補内正解）
rk = df[df.n_in_cand > 0].copy(); rk['rank'] = 1.0 / rk.rr
med_rank = {p: float(np.median(rk[rk.policy == p]['rank'])) for p in pols}

# ---- 6. 相対 MDE（§13.6） --------------------------------------------------
def _rel_mde(col, a_, b_, Bn=1000, seed=42 + 61):
    A = df[df.policy == a_][['user', 'ts', 'pos', col]].rename(columns={col: 'a'})
    B_ = df[df.policy == b_][['user', 'ts', 'pos', col]].rename(columns={col: 'b'})
    j = A.merge(B_, on=['user', 'ts'])
    j = j[j.pos_x > 0] if 'pos_x' in j else j[j.pos_y > 0]
    gg = j.groupby('user')[['a', 'b']].agg(['sum', 'count'])
    ds = (gg[('b', 'sum')] - gg[('a', 'sum')]).to_numpy(float)
    cnt = gg[('b', 'count')].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(ds), size=(Bn, len(ds)))
    draws = ds[idx].sum(1) / cnt[idx].sum(1)
    return dict(mean_a=float(j.a.mean()), mean_b=float(j.b.mean()),
                diff=float(j.b.mean() - j.a.mean()), sd=float(draws.std()),
                rel_mde=float(2.8 * draws.std() / max(j.a.mean(), 1e-12)))
mde = {f'{a_}->{b_}': {c: _rel_mde(c, a_, b_) for c in ('rr', 'hit')}
       for a_, b_ in (('relevance', 'fixed_0'), ('fixed_0', 'z_fixed_1'))}

# ---- 7. 候補検索と天井（§9.1, §11.2, §12） --------------------------------
un = _j('exp_union.json'); fi = _j('exp_final.json'); au = _j('exp_audit.json')
recall = dict(C=[r['C'] for r in un['curve']],
              svd=[r['svd'] for r in un['curve']], cooc=[r['cooc'] for r in un['curve']],
              blend=[r['blend'] for r in un['curve']],
              union=[r['union_proper'] if 'union_proper' in r else r['union'] for r in un['curve']],
              n_targets=un['n_targets'], replay=un['replay'])
decay = dict(C=[r['C'] for r in fi['curve']],
             baseline=[r['baseline'] for r in fi['curve']],
             decay=[r['decay'] for r in fi['curve']],
             mrr=fi['mrr'], med_rank=fi['med_rank'], n_both=fi['n_both'])
ceiling = dict(cap=[c['cap'] for c in au['ceiling']],
               train=[c['train_rows_cover'] for c in au['ceiling']],
               test=[c['test_high_cover'] for c in au['ceiling']])

# ---- 8. 全体ファネル（§6 の summary） --------------------------------------
rel = NS['summary'][NS['summary'].policy == 'relevance'].iloc[0]
funnel = dict(stage=['① 高評価レビュー', '② 学習カタログ内', '③ 候補M冊内', '④ 最終2冊に的中'],
              n=[int(rel.positive_reviews), int(rel.positive_reviews * rel.target_in_catalog),
                 int(rel.positive_reviews * rel.target_in_candidates), int(rel.hits)])


# ---- 9. 順位 ECDF（§13.5 の生データ） ---------------------------------------
rank_ecdf = {}
for p_ in pols:
    s_ = df[(df.policy == p_) & (df.n_in_cand > 0)]
    r_ = np.sort((1.0 / s_.rr).to_numpy(float))
    rank_ecdf[p_] = [float(x) for x in r_]
rank_meta = dict(n=len(rank_ecdf[pols[0]]),
                 frac_lt2={p_: float((np.array(rank_ecdf[p_]) <= 2).mean()) for p_ in pols},
                 frac_lt10={p_: float((np.array(rank_ecdf[p_]) <= 10).mean()) for p_ in pols})

# ---- 10. 候補内 r のスケール診断（§11.1 の「動く幅」） ---------------------
#   同じ alpha でも orig と z では log q の振れ幅が 1 桁違う、を数値で示す。
unit = NS['unit']
_pop = NS['pop']

def _rec(h, tau=None):
    H = np.asarray(h[-20:])
    if len(H) == 0:
        return .15 * _pop
    p_ = unit(F_[H].mean(0)) if tau is None else unit(
        (F_[H] * np.exp(-(len(H) - 1 - np.arange(len(H))) / tau)[:, None]).sum(0))
    return .85 * (1 + F_ @ p_) / 2 + .15 * _pop

def _topc(r, blocked, c):
    s_ = np.asarray(r, np.float64).copy()
    if len(blocked):
        s_[np.fromiter(blocked, dtype=int)] = -np.inf
    finite = np.flatnonzero(np.isfinite(s_)); n_ = min(c, len(finite))
    if not n_:
        return np.array([], dtype=int)
    sc_ = s_[finite]; cut_ = np.partition(sc_, len(sc_) - n_)[len(sc_) - n_]
    ab = finite[sc_ > cut_]; ti = finite[sc_ == cut_][:n_ - len(ab)]
    cand_ = np.r_[ab, ti]
    return cand_[np.lexsort((cand_, -s_[cand_]))]

F_ = NS['F']
_rstd, _lq = [], {1: [], 8: []}
for uid, history, blocks, audit in NS['episodes'](past, test, 40, SEED + 2):
    seen = set(history); h = history.copy()
    for ts, books, targets in blocks:
        if len(F_) - len(seen) < K:
            new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new); continue
        audit['evaluated_rows'] += len(books)
        r = _rec(h); cand = _topc(r, seen, M); rc = r[cand].astype(float)
        z = (rc - rc.mean()) / (rc.std() + 1e-12); z = np.clip(z, -3.0, 3.0)
        _rstd.append(float(rc.std()))
        for a in (1, 8):
            # log q の振れ幅 = 0.5*alpha*std(r)（orig）と 0.5*alpha*std(z)（z 標準化）
            _lq[a].append((float(0.5 * a * rc.std()),
                           float(0.5 * a * np.clip(z, -3.0, 3.0).std())))
        new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new)
scale_diag = dict(n_steps=len(_rstd), r_std_median=float(np.median(_rstd)),
                  r_std_q10=float(np.quantile(_rstd, .1)), r_std_q90=float(np.quantile(_rstd, .9)),
                  logq_std={str(a): dict(orig=float(np.median([x[0] for x in _lq[a]])),
                                         zscore=float(np.median([x[1] for x in _lq[a]])))
                            for a in (1, 8)})

out = dict(power=power, ild_share=ild_share, grid_terms=grid_terms, alpha_scale=alpha_scale,
           frontier=frontier, frontier_meta=frontier_meta,
           test_table=test_table, sign=sign, med_rank=med_rank, mde=mde,
           recall=recall, decay=decay, ceiling=ceiling, funnel=funnel,
           main_metrics=dict(mrr=tef['mrr'], ild=tef['ild']),
           rank_ecdf=rank_ecdf, rank_meta=rank_meta, scale_diag=scale_diag,
           boot=te['boot'], ild_weight=ILD_WEIGHT, K=K, M=M)
json.dump(out, open(str(CACHE / 'fig_data.json'), 'w'), indent=1, ensure_ascii=False)
print('saved fig_data.json', f'[{time.time()-t0:.1f}s]')
print('power@n=39', power['power_at_ncand'], 'n_req', power['n_required'])
print('feasible z', frontier_meta['feasible_z'], 'orig', frontier_meta['feasible_orig'])
print('sign', {k: (v['better'], v['worse'], round(v['p'], 6)) for k, v in sign.items()})
print('mde', {k: {c: round(v['rel_mde'], 3) for c, v in d.items()} for k, d in mde.items()})
print('med_rank', med_rank)
print('scale_diag', scale_diag)
print('rank_meta', rank_meta)
