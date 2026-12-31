"""§11.1 の alpha 掃引（orig スケール vs 候補内 z 標準化）を JSON に保存する。

図（§15）が使う数値のうち、これだけがキャッシュに無かったもの。
§11.1 のコードと同一（40 利用者, ALPHAS=(0,1,2,4,8)）。
"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.core.context import load_context
from harness.core.paths import CACHE

t0 = time.time()
NS = load_context()
F, K, M, SEED = NS['F'], NS['K'], NS['M'], NS['SEED']
kernel, greedy, ild, episodes = NS['kernel'], NS['greedy'], NS['ild'], NS['episodes']
past, test = NS['past'], NS['test']
unit = NS['unit']


# §10.4 のヘルパをそのまま使う（harness/cells には含めない軽い関数なのでここで定義）
def recency_scores(history, tau=None):
    H = np.asarray(history[-20:])
    if len(H) == 0:
        return .15 * NS['pop']
    if tau is None:
        p = unit(F[H].mean(0))
    else:
        w = np.exp(-(len(H) - 1 - np.arange(len(H))) / tau)
        p = unit((F[H] * w[:, None]).sum(0))
    return .85 * (1 + F @ p) / 2 + .15 * NS['pop']


def top_c10(r, blocked, c):
    s = np.asarray(r, np.float64).copy()
    if len(blocked):
        s[np.fromiter(blocked, dtype=int)] = -np.inf
    finite = np.flatnonzero(np.isfinite(s)); n = min(c, len(finite))
    if not n:
        return np.array([], dtype=int)
    sc = s[finite]; cut = np.partition(sc, len(sc) - n)[len(sc) - n]
    above = finite[sc > cut]; ties = finite[sc == cut][:n - len(above)]
    cand = np.r_[above, ties]
    return cand[np.lexsort((cand, -s[cand]))]


def _z_kernel(cand, r, alpha):
    rr = np.asarray(r, float).copy()
    z = (rr - rr.mean()) / (rr.std() + 1e-12)
    return kernel(cand, np.clip(z, -3.0, 3.0), alpha)


rows, seen_users = [], 0
for uid, history, blocks, audit in episodes(past, test, 40, SEED + 2):
    seen = set(history); h = history.copy()
    for ts, books, targets in blocks:
        if len(F) - len(seen) < K:
            new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new); continue
        audit['evaluated_rows'] += len(books)
        r = recency_scores(h, None); cand = top_c10(r, seen, M)
        rc = r[cand].astype(float); lo, hi = rc.min(), rc.max()
        for tag, kf in (('orig', kernel), ('zscore', _z_kernel)):
            for a in (0., 1., 2., 4., 8.):
                sel = greedy(kf(cand, rc, a), K)
                ids = cand[np.asarray(sorted(sel))]
                rows.append(dict(tag=tag, alpha=a,
                                 mean_r=(r[ids].mean() - lo) / max(hi - lo, 1e-12),
                                 ild=ild(ids)))
        seen_users += 1
        new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new)

g = pd.DataFrame(rows).groupby(['tag', 'alpha'])[['mean_r', 'ild']].mean().round(4)
out = {f'{t}_{a}': dict(mean_r=float(row.mean_r), ild=float(row.ild))
       for (t, a), row in g.iterrows()}
json.dump(dict(sweep=out, n_steps=seen_users), open(str(CACHE / 'exp_alpha_sweep.json'), 'w'), indent=1)
print(g)
print('saved exp_alpha_sweep.json', f'[{time.time()-t0:.1f}s]')
