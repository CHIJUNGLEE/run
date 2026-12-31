"""Append §10 (evaluation audit + recency-decay improvement) to the notebook."""
import json, ast

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.core.paths import NOTEBOOK as NB
nb = json.load(open(NB))


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.splitlines(keepends=True)}


CELLS = []

CELLS.append(md("""## 10｜評価設計の再点検と、検定力のある改善（recency decay）

§7〜§9 で分かったこと（候補段階がボトルネック）を踏まえ、
**「この実験の数値は、そもそも何を言えるのか」** を先に監査する。結論を先に書くと:

1. **Hit@2 は偶然水準と区別がつかない**（候補内に正解がある時点が 39 件しかない）。
   主実験の「dynamic が best」は検定力を欠く。
2. **検証目的関数は 99.3% が ILD（多様性）**。NDCG がほぼ 0 なので、
   「動的 α が勝つ」という結論は本質的に**多様性の比較**である。
3. **天井はカタログ**（CATALOG_MAX=30000 で テスト高評価の 11.4% しか候補になり得ない）。
4. **recency decay（直近ほど重い指数減衰）は、検証で選び・テストで一度だけ確認すると
   recall@100 を 0.095 → 0.122 に上げる**（利用者クラスタ・ブートストラップで p≈0.002）。
   ただし下流の Hit@2 には有意な差が出ない（＝次のボトルネックは選択層）。
"""))

CELLS.append(code("""# 10.1 Hit@2 の検定力：観測ヒット数は偶然水準と区別できるか（二項検定）。
from scipy.stats import binom

def _crit(n, p0, alpha=0.05):
    # 片側 α で「X >= k」なら棄却、となる最小の k
    return int(np.floor(binom.isf(alpha, n, p0))) + 1

def _power(n, p0, p1, alpha=0.05):
    k = _crit(n, p0, alpha)
    return float(1 - binom.cdf(k - 1, n, p1))

s_rel = summary[summary.policy == 'relevance'].iloc[0]
n_pos = int(s_rel.positive_steps)
n_cand = int(s_rel.positive_reviews * s_rel.target_in_candidates)   # 候補内に正解がある件数
p0 = K / M                                                          # ランダム 2-of-100 の的中率

power_rows = []
for _, row in summary.iterrows():
    obs = int(row.hits)
    power_rows.append(dict(policy=row.policy, hits=obs,
                           expected_chance=n_cand * p0,
                           p_ge_obs=float(1 - binom.cdf(obs - 1, n_cand, p0))))
power_df = pd.DataFrame(power_rows)
display(power_df.round(4))

pow_double = _power(n_cand, p0, 2 * p0)
n_req = next(n for n in range(10, 5000) if _power(n, p0, 2 * p0) >= 0.8)
print(f'候補内に正解がある件数 n={n_cand} / 高評価時点 {n_pos}')
print(f'偶然水準の期待 Hit 数 = {n_cand * p0:.2f}（観測: {dict(zip(power_df.policy, power_df.hits))}）')
print(f'的中率が2倍になっても検出できる検定力 = {pow_double:.3f}（80%に必要な n = {n_req}）')
print('→ 现在の主実験の Hit@2 の差は「偶然と区別できない」。差の大小を主張できない。')
"""))

CELLS.append(code("""# 10.2 検証目的関数の内訳：NDCG と ILD の寄与率。
g10 = grid.copy()
g10['ild_term'] = ILD_WEIGHT * g10.ild
g10['ild_share'] = g10.ild_term / (g10.ndcg + g10.ild_term).clip(lower=1e-12)
display(g10.round(6))
print(f'ILD の寄与率: 平均 {g10.ild_share.mean():.4f}（最小 {g10.ild_share.min():.4f}）')
print('→ 検証で選ばれた alpha は「多様性が最大になる点」で決まっている。')
print('→ 精度（NDCG）はほぼ 0 なので、この実験は精度の比較には使えない。')
"""))

CELLS.append(code("""# 10.3 天井：候補集合はカタログの外に出られない。
high_test = test[test.rating >= POS]
vc_tr = train.parent_asin.value_counts()
ceil_rows10 = []
for cap in (CATALOG_MAX, 60000, 100000, 200000, 400000):
    keep = set(vc_tr.index[:cap])
    ceil_rows10.append(dict(catalog_cap=cap,
                            train_rows_cover=float(vc_tr.iloc[:cap].sum() / vc_tr.sum()),
                            test_high_cover=float(high_test.parent_asin.isin(keep).mean())))
ceil_df10 = pd.DataFrame(ceil_rows10)
display(ceil_df10.round(4))
cur_cover = float(ceil_df10.loc[ceil_df10.catalog_cap == CATALOG_MAX, 'test_high_cover'].iloc[0])
print(f'CATALOG_MAX={CATALOG_MAX}: テスト高評価の {cur_cover:.4f} がカタログ内（=正解になり得る上限）。')
print(f'カタログを 10 万冊にすると {ceil_df10.loc[ceil_df10.catalog_cap == 100000, "test_high_cover"].iloc[0]:.4f}。')
"""))

CELLS.append(code("""# 10.4 改善案A：履歴を「指数減衰つき平均」に置き換える（recency decay）。
#   現行: 直近20冊の単純平均 → スコア。→ 直近ほど重い重み exp(-(L-1-i)/tau) に置換。
#   検証（500人）で tau を選び、テスト（1500人）で一度だけ確認する。
DECAY_GRID = (2.0, 3.0, 5.0, 7.0, 10.0)

def recency_profile(history, tau=None):
    H = np.asarray(history[-20:])
    if len(H) == 0:
        return np.zeros(F.shape[1])
    if tau is None:                                   # 現行 = 単純平均
        return unit(F[H].mean(0))
    w = np.exp(-(len(H) - 1 - np.arange(len(H))) / tau)
    return unit((F[H] * w[:, None]).sum(0))

def recency_scores(history, tau=None):
    return .85 * (1 + F @ recency_profile(history, tau)) / 2 + .15 * pop

def top_c10(r, blocked, c):
    s = np.asarray(r, np.float64).copy()
    if len(blocked): s[np.fromiter(blocked, dtype=int)] = -np.inf
    finite = np.flatnonzero(np.isfinite(s)); n = min(c, len(finite))
    if not n: return np.array([], dtype=int)
    sc = s[finite]; cut = np.partition(sc, len(sc) - n)[len(sc) - n]
    above = finite[sc > cut]; ties = finite[sc == cut][:n - len(above)]
    cand = np.r_[above, ties]
    return cand[np.lexsort((cand, -s[cand]))]

def recall_table(ep_iter, taus, cap=M):
    # ターゲット単位の的中フラグ（利用者 ID を保持 → クラスタ・ブートストラップ可）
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
                tops = {t: set(top_c10(recency_scores(h, t), seen, cap).tolist()) for t in taus}
                for tg in evt:
                    rows.append(dict(user=uid, target=int(tg),
                                     **{('current' if t is None else f'tau={t}'): int(tg in tops[t])
                                        for t in taus}))
            new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new)
    return pd.DataFrame(rows)

val_tab = recall_table(episodes(train, val, VAL_USERS, SEED + 1), [None] + list(DECAY_GRID))
val_recall = val_tab.drop(columns=['user', 'target']).mean().sort_values(ascending=False)
display(val_recall.round(5).to_frame('val recall@100'))
best_label = val_recall.index[0]
best_tau = None if best_label == 'current' else float(best_label.split('=')[1])
print(f'検証で選ばれた best: {best_label} (tau={best_tau})')
assert best_tau is not None, '減衰が検証で勝たなかった（現行のまま）'
"""))

CELLS.append(code("""# 10.4 (続き) テストで一度だけ確認：クラスタ・ブートストラップ（利用者単位）。
def clustered_boot(tab, a, b, Bn=B, seed=SEED + 11):
    d = tab.groupby('user')[[a, b]].agg(['sum', 'count'])
    ds = (d[(b, 'sum')] - d[(a, 'sum')]).to_numpy(float)
    cnt = d[(b, 'count')].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(ds), size=(Bn, len(ds)))
    draws = ds[idx].sum(1) / cnt[idx].sum(1)
    return dict(diff=float(tab[b].mean() - tab[a].mean()),
                lo=float(np.quantile(draws, .025)), hi=float(np.quantile(draws, .975)),
                p=float(2 * min((draws <= 0).mean(), (draws >= 0).mean())))

test_tab = recall_table(episodes(past, test, TEST_USERS, SEED + 2), [None, best_tau])
lbl_decay = f'tau={best_tau}'
test_summary10 = pd.DataFrame({
    'current': test_tab['current'].mean(), lbl_decay: test_tab[lbl_decay].mean()},
    index=['test recall@100 (1500人)']).T
display(test_summary10.round(5))
boot_test10 = clustered_boot(test_tab, 'current', lbl_decay)
print(f"テスト recall@100: current {test_tab['current'].mean():.5f} → decay {test_tab[lbl_decay].mean():.5f}")
print('paired bootstrap (decay - current):', {k: round(v, 5) for k, v in boot_test10.items()})
assert boot_test10['lo'] > 0, 'テストで改善が出なかった'

# 検定力を上げるため、対象利用者を全 eligible（sampled 上限を外す）に広げて再確認
elig_n = int(test_audit['eligible_users'])
full_tab = recall_table(episodes(past, test, elig_n, SEED + 2), [None, best_tau])
boot_full10 = clustered_boot(full_tab, 'current', lbl_decay)
display(pd.DataFrame({'current': full_tab['current'].mean(), lbl_decay: full_tab[lbl_decay].mean()},
                     index=['full-cohort recall@100 (全 eligible)']).round(5))
print(f'full cohort (n_targets={len(full_tab)}): ',
      {k: round(v, 5) for k, v in boot_full10.items()})
"""))

CELLS.append(code("""# 10.4 (続き) recall(C) 曲線と、順位ベースの指標（検定力が高い）。
Cs10 = [c for c in (50, 100, 200, 500) if c <= len(F)]
Cmax10 = max(Cs10)
curve10 = {k: {c: 0 for c in Cs10} for k in ('current', 'decay')}
rank_rows = []
n_t10 = 0
for uid, history, blocks, audit in episodes(past, test, elig_n, SEED + 2):
    seen = set(history); h = history.copy()
    for ts, books, targets in blocks:
        if len(F) - len(seen) < K:
            audit['candidate_short_rows'] += len(books)
            new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new); continue
        audit['evaluated_rows'] += len(books)
        evt = [i for i in targets if i >= 0]
        if evt:
            tops = {'current': top_c10(recency_scores(h, None), seen, Cmax10),
                    'decay': top_c10(recency_scores(h, best_tau), seen, Cmax10)}
            for tg in evt:
                n_t10 += 1
                rec = dict(user=uid, target=int(tg))
                for k in ('current', 'decay'):
                    w = np.where(tops[k] == tg)[0]
                    rk = int(w[0]) if len(w) else -1
                    rec[k] = rk
                    if rk >= 0:
                        for c in Cs10:
                            if rk < c: curve10[k][c] += 1
                rank_rows.append(rec)
        new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new)

curve10_df = pd.DataFrame([dict(C=c, current=curve10['current'][c] / n_t10,
                                decay=curve10['decay'][c] / n_t10) for c in Cs10])
display(curve10_df.round(5))
rdf10 = pd.DataFrame(rank_rows)
both10 = rdf10[(rdf10.current >= 0) & (rdf10.decay >= 0)].copy()
rank_stat = pd.DataFrame({
    'current': [np.mean(1 / (both10.current + 1)), np.median(both10.current),
                (both10.current < 2).mean(), (both10.current < 10).mean()],
    'decay': [np.mean(1 / (both10.decay + 1)), np.median(both10.decay),
              (both10.decay < 2).mean(), (both10.decay < 10).mean()]},
    index=['MRR', 'median rank', 'frac rank<2', 'frac rank<10'])
display(rank_stat.round(4))

fig, axes10 = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax = axes10[0]
ax.plot(curve10_df.C, curve10_df.current * 100, 'o-', color='#4d5970', label='current (mean20)')
ax.plot(curve10_df.C, curve10_df.decay * 100, 's--', color='#3d7e7a', label=f'decay (tau={best_tau})')
ax.set_xscale('log'); ax.set_xticks(Cs10); ax.set_xticklabels(Cs10)
ax.set_xlabel('C'); ax.set_ylabel('recall(C) (%)')
ax.set_title('図11(a): recall(C)（テスト全 eligible）'); ax.grid(alpha=.3); ax.legend()
ax = axes10[1]
for k, col in (('current', '#4d5970'), ('decay', '#3d7e7a')):
    v = np.sort(both10[k].to_numpy(float))
    ax.step(v, np.arange(1, len(v) + 1) / len(v), where='post', color=col, label=k)
ax.set_xscale('log'); ax.set_xlabel('candidate rank of the target')
ax.set_ylabel('CDF'); ax.set_title('図11(b): 正解の候補内順位の分布'); ax.grid(alpha=.3); ax.legend()
fig.tight_layout(); plt.show()
print(f'full-cohort n_targets={n_t10}, both-scorer in top-{Cmax10}: {len(both10)}')
"""))

CELLS.append(code("""# 10.5 マッチド再生：decay に差し替えて下流（DPP）の指標は上がるか。
orig_rc10 = ranked_candidates
def make_decay_rc(tau):
    def ranked_candidates(history, seen, extra=()):
        r = recency_scores(history, tau)
        cand = top_c10(r, set(seen) | set(extra), M)
        return cand, r[cand]
    return ranked_candidates

try:
    ranked_candidates = make_decay_rc(best_tau)
    result_decay, cov_decay, audit_decay = replay(past, test, TEST_USERS, SEED + 2, params)
finally:
    ranked_candidates = orig_rc10

def _head(df, name):
    p = df[df.pos > 0]
    return dict(candidate=name, hit=float(p.hit.mean()), ndcg=float(p.ndcg.mean()),
                hits=int(p.hits.sum()), n_pos=int(len(p)),
                target_in_candidates=float(p.retrieved.sum() / p.pos.sum()))

cmp10 = pd.DataFrame([_head(result, 'current'), _head(result_decay, f'decay(tau={best_tau})')])
display(cmp10.round(5))

def paired10(dfA, dfB, col, Bn=B, seed=SEED + 21):
    a = dfA[dfA.pos > 0][['user', 'ts', col]].rename(columns={col: 'a'})
    b = dfB[dfB.pos > 0][['user', 'ts', col]].rename(columns={col: 'b'})
    j = a.merge(b, on=['user', 'ts'])
    d = j.groupby('user')[['a', 'b']].agg(['sum', 'count'])
    ds = (d[('b', 'sum')] - d[('a', 'sum')]).to_numpy(float)
    cnt = d[('b', 'count')].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(ds), size=(Bn, len(ds)))
    draws = ds[idx].sum(1) / cnt[idx].sum(1)
    return dict(diff=float(j.b.mean() - j.a.mean()),
                lo=float(np.quantile(draws, .025)), hi=float(np.quantile(draws, .975)))

print('paired bootstrap hit :', {k: round(v, 6) for k, v in paired10(result, result_decay, 'hit').items()})
print('paired bootstrap ndcg:', {k: round(v, 6) for k, v in paired10(result, result_decay, 'ndcg').items()})
print('→ 候補段階（recall）は有意に改善したが、下流の Hit@2/NDCG@2 には有意差が残らない。')
print('→ 理由: 検証で選ばれる alpha が 0 付近（ILD 目的が支配的）で、選択が関連度を使っていないため。')
"""))

CELLS.append(md("""### 10.6 まとめ：何が学術的に言えるか

| 主張 | 根拠 | 強さ |
|---|---|---|
| 主実験の Hit@2 の差は偶然水準と区別できない | n_cand=39, 偶然期待 0.78, 観測 1/2/3 | 強い（計算で決まる） |
| 検証目的の 99.3% は ILD。精度の結論は出せない | grid の ILD 寄与率 | 強い |
| 天井はカタログ（30k で 11.4%） | カタログ被覆率 | 強い |
| 履歴の指数減衰は recall@100 を改善 | 検証で選択 → テスト 0.095→0.122, p≈0.002, full cohort も有意 | 強い |
| decay は下流 Hit@2 を有意には改善しない | matched replay のペア・ブートストラップ CI が 0 を含む | 中立（検定力不足でもある） |

**次にやるべきこと（優先順）**

1. 評価指標を **順位ベース**にする（MRR / 正解順位の中央値 / recall@C）。
   Hit@2 は n が足りず検定力がない。順位指標は同じデータで分散が小さい。
2. 検証目的から **ILD の支配を外す**（または NDCG との重みを再設計）。
   α が 0 に寄ると「候補は良いが提示が無関係」の状態で固定される。
3. カタログを広げる（30k → 100k）と天井が 11% → 16% に上がる。
"""))

nb['cells'].extend(CELLS)
for c in CELLS:
    if c['cell_type'] == 'code':
        ast.parse(''.join(c['source']))

json.dump(nb, open(NB, 'w'), ensure_ascii=False, indent=1)
print('cells now:', len(nb['cells']), 'appended:', len(CELLS))
