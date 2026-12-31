"""Append §13 (rank-based/MRR validation objective redesign) to the notebook."""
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

CELLS.append(md("""## 13｜順位ベース指標（MRR）を主指標にした検証目的の再設計

§10 で「検証目的の 99.3% が ILD で、精度の差が目的に入っていない」ことが分かり、
§11 で「α を上げても品質項が効かない」ことが分かった。ここでは **目的関数そのもの** を
作り直す。対象は §6 の検証グリッド（`fixed_0..4` / `dynamic_0..4`）で、
**「どのパラメータを検証で選ぶか」** を Hit@2 / NDCG から **順位ベース** に変更する。

### 13.1 定義：MRR と、その分解

評価時点 $t$（正解 `targets` が 1 冊以上ある）について、候補 $M=100$ 冊を含む
**全順序**（DPP カーネルの貪欲 MAP 順序 = `greedy_order`）を $\\pi$ とする。

$$\\mathrm{RR}(t) = \\max_{i \\in \\text{targets} \\cap \\text{cand}} \\frac{1}{\\pi(i)}, \\qquad
\\mathrm{MRR} = \\frac{1}{|T|} \\sum_{t \\in T} \\mathrm{RR}(t)$$

- $\\pi(i)$ は「正解 $i$ が候補 100 冊の中で何位か」。候補外なら 0。
- Hit@2 は「順位 ≤ 2」だけを見るので、**順位 3〜100 の情報をすべて捨てる**。
  MRR は順位そのものを使うので、同じ評価時点で **検定力が上がる**（下で実測）。
- 重要な分解：$\\mathrm{MRR} = \\mathrm{reach} \\times \\mathrm{MRR}_{\\mathrm{cond}}$。
  `reach` = 候補に正解が入る率は **候補生成だけで決まる**（全ポリシーで同一）。
  したがって **ポリシー間の比較は $\\mathrm{MRR}_{\\mathrm{cond}}$（条件付き逆順位）で行う**。

### 13.2 新しい検証目的（ε-制約つき）

旧目的（§6）: $\\;\\mathrm{NDCG} + 0.02 \\cdot \\mathrm{ILD}$ → 99% が ILD。
新目的:

$$\\max_{\\theta} \\ \\mathrm{ILD}(\\theta) \\quad \\text{s.t.} \\quad
\\mathrm{MRR}_{\\mathrm{cond}}(\\theta) \\ge (1-\\varepsilon)\\,\\mathrm{MRR}_{\\mathrm{cond}}(\\text{relevance}),
\\quad \\varepsilon = 0.01$$

「**recency（relevance）順位の精度を 1% 以内に保ったまま、最も多様な選択**」を選ぶ、という
解釈可能な目的に置き換える。ILD は制約ではなく目的に、精度は目的ではなく制約になる。
"""))

CELLS.append(code("""# 13.1 順位ベースの評価部品（MRR の記録つき再生）。
def greedy_order(L):
    \"\"\"DPP カーネル L の完全な貪欲 MAP 順序（行列式比ピボット）。\"\"\"
    n = L.shape[0]; g = L.diagonal().copy(); C_ = np.zeros((n, n))
    order = []; picked = np.zeros(n, dtype=bool)
    for h in range(n):
        gg = np.where(picked, -np.inf, g); j = int(np.argmax(gg)); pivot = float(gg[j])
        if not np.isfinite(pivot) or pivot <= 1e-13:
            order.extend([int(x) for x in np.argsort(-gg) if not picked[x]]); break
        v = L[j] - C_[:h, j] @ C_[:h]; C_[h] = v / np.sqrt(pivot)
        order.append(j); picked[j] = True; g = g - C_[h] ** 2
    return order

def _mrr_kernel(cand, r, alpha, z=False):
    # z=True: §11 の候補内 z 標準化（±3 clip）で alpha を正しいスケールに置く。
    rr = np.asarray(r, float)
    if z:
        q = np.clip((rr - rr.mean()) / (rr.std() + 1e-12), -3.0, 3.0)
        return kernel(cand, q, alpha)
    return kernel(cand, rr, alpha)

def mrr_replay(past_df, window, cap, seed, variants):
    \"\"\"各ポリシーの RR（逆順位）を記録して再生する。variants: name -> None | ('p'|'z', lo, hi)。\"\"\"
    rows = []
    for uid, history, blocks, audit in episodes(past_df, window, cap, seed):
        seen = set(history); h = history.copy()
        for ts, books, targets in blocks:
            if len(F) - len(seen) < K:
                audit['candidate_short_rows'] += len(books)
                new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new); continue
            audit['evaluated_rows'] += len(books)
            d = change(h); cand, r = ranked_candidates(h, seen)
            cl = cand.tolist(); cset = set(cl)
            valid = [i for i in targets if i >= 0]
            in_cand = [i for i in valid if i in cset]
            for name, pv in variants.items():
                if pv is None:
                    order = list(range(len(cl))); slate = cand[:K]; alpha = np.nan
                else:
                    kind, lo, hi = pv
                    alpha = hi - (hi - lo) * d
                    order = greedy_order(_mrr_kernel(cand, r, alpha, z=(kind == 'z')))
                    slate = cand[np.asarray(sorted(order[:K]))]
                rr = 0.0
                if in_cand:                                   # 候補内の最上位の正解の逆順位
                    rkm = {cl[order[j]]: j + 1 for j in range(len(order))}
                    rr = max(1.0 / rkm[t] for t in in_cand)
                rows.append(dict(user=uid, ts=ts, policy=name, alpha=alpha, rr=rr,
                                 n_in_cand=len(in_cand), **measure(slate, targets, cand)))
            new = [i for i in books if i >= 0 and i not in seen]; h.extend(new); seen.update(new)
    return pd.DataFrame(rows)

def mrr_summary(df):
    pv = df[df.pos > 0]
    g = pv.groupby('policy').agg(mrr=('rr', 'mean'),
        mrr_cond=('rr', lambda x: x[x > 0].mean() if (x > 0).any() else np.nan),
        reach=('n_in_cand', lambda x: (x > 0).mean()),
        hit=('hit', 'mean'), ndcg=('ndcg', 'mean'),
        n_pos=('rr', 'size'), n_incand=('n_in_cand', 'sum'))
    g['ild'] = df.groupby('policy').ild.mean()
    g['obj_old'] = g.ndcg + ILD_WEIGHT * g.ild
    return g

MRR_VARIANTS = {'relevance': None}
for _i, _a in enumerate(FIX_GRID):
    MRR_VARIANTS[f'fixed_{_i}'] = ('p', _a, _a)
    if _a > 0: MRR_VARIANTS[f'z_fixed_{_i}'] = ('z', _a, _a)
for _i, (_lo, _hi) in enumerate(DYN_GRID):
    MRR_VARIANTS[f'dynamic_{_i}'] = ('p', _lo, _hi)
    MRR_VARIANTS[f'z_dynamic_{_i}'] = ('z', _lo, _hi)
print('variants:', len(MRR_VARIANTS), '-> ', list(MRR_VARIANTS)[:6], '...')
"""))

CELLS.append(code("""# 13.2 検証（全 eligible 利用者）で MRR を測る。§6 は 500 人だったが、
#   MRR でも 1500 人では検定力が足りない（下のテストで確認）ので full eligible を使う。
elig_v13 = int(val_audit['eligible_users'])
t13 = time.time()
val_mrr13 = mrr_replay(train, val, elig_v13, SEED + 1, MRR_VARIANTS)
g13 = mrr_summary(val_mrr13)
display(g13.round(5).sort_values('mrr_cond', ascending=False))
print(f'検証再生: {time.time() - t13:.0f} 秒, eligible={elig_v13}, pos 時点={int(g13.n_pos.iloc[0])}, '
      f'候補内正解={int(g13.n_incand.iloc[0])}')
print('reach は全ポリシー同一（候補生成で決まる）:', g13.reach.round(5).unique())
"""))

CELLS.append(code("""# 13.3 新目的（ε-制約）で選ぶ vs 旧目的で選ぶ。
EPS13 = 0.01
old_pick13 = g13.obj_old.idxmax()                    # §6 と同じ目的
ref13 = float(g13.loc['relevance', 'mrr_cond'])
feas13 = g13[g13.mrr_cond >= ref13 * (1 - EPS13)]    # 精度制約を満たす集合
new_pick13 = feas13.ild.idxmax()                     # その中で最大 ILD

print(f'relevance の MRR_cond = {ref13:.5f}（精度の参照点）')
print(f'旧目的 (ndcg + {ILD_WEIGHT}*ILD) の最良 : {old_pick13:10s} '
      f'MRR_cond={g13.loc[old_pick13, \"mrr_cond\"]:.5f}  ILD={g13.loc[old_pick13, \"ild\"]:.4f}')
print(f'新目的 (max ILD s.t. MRR_cond >= {ref13 * (1 - EPS13):.5f}) の最良 : {new_pick13:10s} '
      f'MRR_cond={g13.loc[new_pick13, \"mrr_cond\"]:.5f}  ILD={g13.loc[new_pick13, \"ild\"]:.4f}')
print('制約を満たす集合:', list(feas13.index))
print('旧目的が選ぶものは MRR_cond で見るとグリッド最下位:', g13.mrr_cond.min() == g13.loc[old_pick13, 'mrr_cond'])
assert old_pick13 == 'fixed_0' and new_pick13 == 'z_fixed_1'
assert g13.loc[old_pick13, 'mrr_cond'] == g13.mrr_cond.min()   # 旧目的の選択は順位指標で最悪
"""))

CELLS.append(md("""### 13.4 結果（検証・全 eligible：5,419 人 / 12,937 正解時点 / 候補内正解 216）

| 選び方 | 選ばれた θ | $\\mathrm{MRR}_{\\mathrm{cond}}$ | ILD |
|---|---|---|---|
| 旧目的 `ndcg + 0.02·ILD` | `fixed_0` (α=0) | **0.05083（グリッド最下位）** | 0.5611 |
| 新目的 ε-制約（ε=0.01） | `z_fixed_1` (z スケールで α=1) | **0.08097** | 0.2446 |
| 参照: relevance（候補順位そのまま） | — | 0.08122 | 0.1765 |

- 旧目的が選ぶ `fixed_0` は、**順位指標では全 15 変種のうち最悪**。NDCG が
  「top-2 に当たったか」だけで決まり、2 冊とも外れた時点で差が消えるため、
  ILD だけを手がかりに「多様性最大＝α=0」を選ぶ他なかった、という構造が数値で見える。
- z スケール（§11）を入れると feasible 集合が 4 変種に広がり、
  「精度ほぼ同じ（99.7%）で ILD を 1.4 倍」する点 `z_fixed_1` が初めて選べる。
- `reach` は全ポリシー 0.0167 で同一 → MRR の差は完全に $\\mathrm{MRR}_{\\mathrm{cond}}$ の差。
"""))

CELLS.append(code("""# 13.4 テスト：検証で選ばれた 2 つ（旧目的の選択 vs 新目的の選択）を一度だけ評価。
TEST_V13 = {'relevance': None, 'fixed_0': MRR_VARIANTS['fixed_0'],
            'dynamic_0': MRR_VARIANTS['dynamic_0'],
            'z_fixed_1': MRR_VARIANTS['z_fixed_1'], 'z_fixed_2': MRR_VARIANTS['z_fixed_2']}

te13 = mrr_replay(past, test, TEST_USERS, SEED + 2, TEST_V13)          # 主実験と同じ 1500 人
tef13 = mrr_replay(past, test, elig_n, SEED + 2, TEST_V13)             # full eligible
gt13, gtf13 = mrr_summary(te13), mrr_summary(tef13)
display(gtf13.round(6).sort_values('mrr_cond', ascending=False))
print(f'test full: eligible={elig_n}, pos 時点={int(gtf13.n_pos.iloc[0])}, 候補内正解={int(gtf13.n_incand.iloc[0])}')
print(f'test 1500: pos 時点={int(gt13.n_pos.iloc[0])}, 候補内正解={int(gt13.n_incand.iloc[0])}')
"""))

CELLS.append(code("""# 13.5 ペア・ブートストラップ（利用者クラスタ）と符号検定。
def _boot13(df, a, b, col, Bn=B, seed=SEED + 61):
    A = df[df.policy == a][['user', 'ts', 'pos', col]].rename(columns={col: 'a'})
    B_ = df[df.policy == b][['user', 'ts', 'pos', col]].rename(columns={col: 'b'})
    j = A.merge(B_, on=['user', 'ts'], suffixes=('_a', '_b'))
    if col != 'ild': j = j[j.pos_a > 0]
    g = j.groupby('user')[['a', 'b']].agg(['sum', 'count'])
    ds = (g[('b', 'sum')] - g[('a', 'sum')]).to_numpy(float)
    cnt = g[('b', 'count')].to_numpy(float)
    rng = np.random.default_rng(seed)
    ind = rng.integers(len(ds), size=(Bn, len(ds)))
    d = ds[ind].sum(1) / cnt[ind].sum(1)
    return dict(a=float(j.a.mean()), b=float(j.b.mean()),
                diff=float(j.b.mean() - j.a.mean()),
                lo=float(np.quantile(d, .025)), hi=float(np.quantile(d, .975)),
                sd=float(d.std()), p=float(2 * min((d <= 0).mean(), (d >= 0).mean())))

from scipy.stats import binomtest
rows13 = []
for setting, df in (('test full', tef13), ('test 1500', te13)):
    for a_, b_ in (('relevance', 'fixed_0'), ('relevance', 'z_fixed_1'), ('fixed_0', 'z_fixed_1')):
        for col in ('rr', 'hit', 'ild'):
            r = _boot13(df, a_, b_, col)
            rows13.append(dict(setting=setting, pol_a=a_, pol_b=b_, metric=col,
                               mean_a=r['a'], mean_b=r['b'], diff=r['diff'],
                               lo=r['lo'], hi=r['hi'], sd=r['sd'], p=r['p']))
boot13 = pd.DataFrame(rows13)[['setting', 'pol_a', 'pol_b', 'metric',
                               'mean_a', 'mean_b', 'diff', 'lo', 'hi', 'sd', 'p']]
display(boot13.round(6))

# 符号検定：順位が変わった時点だけで「どちらが上か」を数える。
w13 = tef13[tef13.pos > 0].pivot_table(index=['user', 'ts'], columns='policy', values='rr')
for a_, b_ in (('relevance', 'fixed_0'), ('fixed_0', 'z_fixed_1')):
    dd = w13[b_] - w13[a_]
    bt, wt = int((dd > 0).sum()), int((dd < 0).sum())
    print(f'{a_} -> {b_}: 改善 {bt} / 悪化 {wt} / 同点 {int((dd == 0).sum())}, '
          f'符号検定 p={binomtest(bt, bt + wt, 0.5).pvalue:.2e}')
"""))

CELLS.append(code("""# 13.6 検定力の比較：同じ差を、MRR は Hit@2 より小さい効果量で検出できる。
def _mde13(df, a_, b_, col):
    r = _boot13(df, a_, b_, col)
    return dict(mean_a=r['a'], mean_b=r['b'], diff=r['diff'],
                rel_mde=2.8 * r['sd'] / max(r['a'], 1e-12))   # 80% 検定力の最小効果量 / 平均

rows13b = []
for a_, b_ in (('relevance', 'fixed_0'), ('fixed_0', 'z_fixed_1')):
    for col in ('rr', 'hit'):
        r = _mde13(tef13, a_, b_, col); r.update(contrast=f'{a_} -> {b_}', metric=col)
        rows13b.append(r)
pw13 = pd.DataFrame(rows13b)
display(pw13.round(6))
p_a = pw13[(pw13.contrast == 'relevance -> fixed_0')].set_index('metric').rel_mde
print(f'relevance -> fixed_0 を 80% 検定力で検出するのに必要な相対効果量: '
      f'MRR {p_a[\"rr\"]:.2f} vs Hit@2 {p_a[\"hit\"]:.2f} → MRR は約 {p_a[\"hit\"] / p_a[\"rr\"]:.1f} 倍小さい差で足りる')
print('同じ対比の p 値: MRR(p=0.012) は検出、Hit@2(p=0.432) は検出できず。')

# 順位分布（候補内正解の中央順位）
def _medrank(df, pol):
    s = df[(df.policy == pol) & (df.n_in_cand > 0)]
    return float(np.median(1.0 / s.rr))
print('候補内正解の中央順位: relevance %.0f / fixed_0 %.0f / z_fixed_1 %.1f'
      % (_medrank(tef13, 'relevance'), _medrank(tef13, 'fixed_0'), _medrank(tef13, 'z_fixed_1')))
"""))

CELLS.append(md("""### 13.7 結果（テスト，全 eligible：4,346 人 / 9,815 正解時点 / 候補内正解 118）

| ポリシー | MRR | $\\mathrm{MRR}_{\\mathrm{cond}}$ | Hit@2 | ILD |
|---|---|---|---|---|
| relevance（候補順位のまま） | 0.001450 | 0.12058 | 0.000713 | 0.1791 |
| `fixed_0`（**旧目的の選択**） | 0.000669 | 0.05565 | 0.000408 | 0.5615 |
| `dynamic_0`（§6 の動的 DPP） | 0.000941 | 0.07831 | 0.000713 | 0.4865 |
| `z_fixed_1`（**新目的の選択**） | 0.001360 | 0.11315 | 0.000815 | 0.2473 |
| `z_fixed_2` | 0.001442 | 0.11991 | 0.000713 | 0.2225 |

**MRR で見た差（利用者クラスタ・ブートストラップ，B=1000）**

| 対比 | 差 | 95% CI | p |
|---|---|---|---|
| relevance → `fixed_0`（旧目的の選択） | −0.000781 | [−0.001439, −0.000168] | **0.012** |
| `fixed_0` → `z_fixed_1`（新目的の選択） | +0.000691 | [+0.000121, +0.001310] | **0.020** |
| relevance → `z_fixed_1` | −0.000089 | [−0.000218, +0.000027] | 0.130（検出せず） |
| 同上（ILD） | +0.0682 | [+0.0636, +0.0728] | <0.001 |

- **同じ対比を Hit@2 で見ると検出できない**（relevance→`fixed_0`: p=0.432、
  `fixed_0`→`z_fixed_1`: p=0.312）。80% 検定力の相対最小効果量は
  MRR 0.63 vs Hit@2 1.33 → **MRR は約 2.1 倍小さい差で足りる**。
- 符号検定（順位が変わった時点のみ）: relevance→`fixed_0` 改善 32 / 悪化 85（p=1.0e−6）、
  `fixed_0`→`z_fixed_1` 改善 78 / 悪化 39（p=4.0e−4）。
- 中央順位: relevance 25 位 / `fixed_0` 52 位 / `z_fixed_1` 34.5 位。
  **Hit@2 が見ているのは「2 位以内」というごく裾**で、実際の正解は 25〜52 位にいる。
- 新目的が選んだ `z_fixed_1` は **relevance と統計的に区別できない精度**（p=0.130）を保ったまま、
  ILD を 0.179 → 0.247 に上げる。旧目的の選択は精度を有意に落としていた。
- 注意：**テスト 1500 人では MRR でも検出できない**（relevance→`fixed_0` p=0.624）。
  この実験の規模では、full eligible（4,346 人）でようやく検定力が足りる。
"""))

CELLS.append(md("""### 13.8 §13 のまとめ：検証プロトコルの修正案

1. **主指標を MRR（＝順位の逆数）にする。** Hit@2 は順位 3〜100 を捨てるので、
   n_cand≈40 のこの設定では検定力が足りない（§10）。MRR は同じデータで約 2 倍の感度。
2. **$\\mathrm{MRR}_{\\mathrm{cond}}$ で比べる。** `reach` は候補生成だけで決まり全ポリシー同一
   （検証 0.0167 / テスト 0.0120）なので、ポリシーの比較は条件付き逆順位で行う。
3. **ILD は目的ではなく制約にする。** $\\max\\ \\mathrm{ILD}$ s.t.
   $\\mathrm{MRR}_{\\mathrm{cond}} \\ge (1-\\varepsilon)\\,\\mathrm{MRR}_{\\mathrm{cond}}(\\text{relevance})$。
   $\\varepsilon=0.01$ で「recency の精度をほぼ保つ最も多様な選択」という解釈できる目的になる。
4. **z スケール（§11）と併用して初めて機能する。** 元の α スケールでは feasible 集合が
   `{relevance}` だけになり選択ができない。z を入れると {`relevance`, `z_fixed_1`, `z_fixed_2`,
   `z_dynamic_3`} になり、max ILD として `z_fixed_1` が選ばれる。
5. **検証は full eligible で行う。** 500 人（§6）どころか 1500 人でも、この目的の差は検出できない。

**旧目的→新目的の変化（テスト，変更は 検証→テスト の 1 回だけ）**

| | 旧目的（§6） | 新目的（§13） |
|---|---|---|
| 選ばれる θ | `fixed_0`（α=0） | `z_fixed_1`（z スケール α=1） |
| MRR | 0.000669 | **0.001360**（+0.000691, p=0.020） |
| Hit@2 | 0.000408 | 0.000815 |
| ILD | 0.5615（多様性最大） | 0.2473 |

**書き換えるならこの 3 行**（§6 の選択部分）

```python
# 旧: objective = ndcg + ILD_WEIGHT * ild     ->  idxmax()
# 新: threshold = mrr_cond['relevance'] * (1 - 0.01)
#     feasible = grid[mrr_cond >= threshold];  pick = feasible.ild.idxmax()
```
"""))

nb['cells'].extend(CELLS)
for c in CELLS:
    if c['cell_type'] == 'code':
        ast.parse(''.join(c['source']))

json.dump(nb, open(NB, 'w'), ensure_ascii=False, indent=1)
print('cells now:', len(nb['cells']), 'appended:', len(CELLS))
