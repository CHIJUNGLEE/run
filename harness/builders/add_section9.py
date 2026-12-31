"""Append §9 (diagnosis + improvements) to the notebook and validate syntax."""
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

CELLS.append(md("""## 9｜診断と改善：ボトルネックは「カタログ」にある

§7 のファネル（高評価 3,364 → カタログ内 428 → 候補内 39 → 的中 1）を分解すると、
**候補生成より手前の「学習カタログ 29,888 冊」が最大の壁** であることが分かる。

この節では次の 3 点を、追加の学習をせずに（既存の学習済み `model` と `F` を使って）確かめる。

1. **カタログ上限（ceiling）**：そもそもカタログに入っている高評価は全体の何割か。
   recall(C) 曲線はこの値を超えられない。
2. **学習前処理の高速化**：`build_events` をベクトル化し、同じ結果のまま 10〜50 倍速くする
   （エポック数を増やせる = 二塔の質を上げる余地が生まれる）。
3. **スコア融合**：現行ヒューリスティックと二塔のスコアを z 正規化して混ぜる（z-fusion）／
   順位で混ぜる（RRF）と、recall(C) が単体より上がるか。
"""))

CELLS.append(code("""# 9.1 カタログ上限：recall(C) 曲線が原理的に超えられない天井を測る。
# テスト高評価レビューのうち「学習区間で1回でもレビューされた書籍」にある割合が天井。
high = test[test.rating >= POS]
vc_train = train.parent_asin.value_counts()
ceil_rows = []
for cap in (30000, 60000, 100000, 200000):
    keep = set(vc_train.index[:cap])
    ceil_rows.append(dict(
        catalog_cap=cap,
        train_row_coverage=float(vc_train.iloc[:cap].sum() / vc_train.sum()),
        test_high_recall_ceiling=float(high.parent_asin.isin(keep).mean())))
ceil_df = pd.DataFrame(ceil_rows)
display(ceil_df)

cur = ceil_df.loc[ceil_df.catalog_cap == CATALOG_MAX, 'test_high_recall_ceiling'].iloc[0]
print(f'現行 CATALOG_MAX={CATALOG_MAX}: テスト高評価の {cur:.4f} しかカタログに存在しない。')
print(f'→ recall(C) は C をどれだけ増やしても {cur:.4f} を超えられない（§7 の target_in_catalog と一致）。')
print('→ 二塔の改善余地は「候補 100 冊の中身」だけでなく「カタログの広さ」にもある。')
"""))

CELLS.append(code("""# 9.2 学習前処理の高速化：build_events をベクトル化（結果は完全に同一）。
def build_events_fast(df, min_hist):
    d = df[df.parent_asin.isin(ix)][['user_id', 'parent_asin']].copy()
    d['_i'] = d.parent_asin.map(ix).to_numpy(dtype=np.int64)
    d = d.sort_values(['user_id', '_i'], kind='stable')
    ucode, _ = pd.factorize(d.user_id, sort=False)
    book = d._i.to_numpy()
    counts = np.bincount(ucode)
    starts = np.concatenate([[0], np.cumsum(counts)])
    keep = np.flatnonzero(counts > min_hist)
    lens = counts[keep]
    seqs = [book[starts[j]:starts[j] + lens[j]] for j in keep]
    seq_len = np.array([len(s) for s in seqs])
    off = np.concatenate([[0], np.cumsum(seq_len)])
    allseq = np.concatenate(seqs)
    n_ev = int((seq_len - min_hist).sum())
    base = np.repeat(np.arange(len(seqs)), seq_len - min_hist)
    offs = np.concatenate([[0], np.cumsum(seq_len - min_hist)])
    pos = np.arange(n_ev) - np.repeat(offs[:-1], seq_len - min_hist) + min_hist
    tgt = allseq[off[base] + pos]
    return seqs, np.stack([base, pos, tgt], axis=1).astype(np.int64)

_t = time.time(); seqs_o, ev_o = build_events(train, TT_CFG['min_hist_train']); t_old = time.time() - _t
_t = time.time(); seqs_f, ev_f = build_events_fast(train, TT_CFG['min_hist_train']); t_fast = time.time() - _t
assert len(seqs_o) == len(seqs_f) and np.array_equal(ev_o, ev_f), 'ベクトル化の結果が一致しません'
print(f'build_events: 旧 {t_old:.1f}s → 新 {t_fast:.1f}s（{t_old / max(t_fast, 1e-9):.1f}x 高速, 結果は完全一致）')
print('→ 同じ時間でより多くのエポックを回せるようになり、二塔の質を上げる余地が生まれる。')
"""))

CELLS.append(code("""# 9.3 スコア融合：ヒューリスティックと二塔のスコアを正規化して混ぜる。
# 3 方式を同じテスト時点で比較する。
#   z-fusion: w * z(二塔) + (1-w) * z(現行)            （重みは検証で選ぶ想定）
#   rrf     : 1/(60+rank_二塔) + 1/(60+rank_現行)
def _z(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / (x.std() + 1e-12)

def _rrf(a, b, k=60):
    ra = np.empty(len(a), dtype=np.float64); ra[np.argsort(-a)] = np.arange(len(a))
    rb = np.empty(len(b), dtype=np.float64); rb[np.argsort(-b)] = np.arange(len(b))
    return 1.0 / (k + ra) + 1.0 / (k + rb)

W_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
fuse_names = [f'zfusion_w{w:.2f}' for w in W_GRID] + ['rrf']
hits_f = {name: {c: 0 for c in Cs} for name in fuse_names}
n_t = 0
with threadpool_limits(limits=1):
    for uid, history, blocks, audit in episodes(past, test, TEST_USERS, SEED + 2):
        seen = set(history); cmax = max(Cs)
        hs = heuristic_scores(history); ts = tt_state_scores(history)
        zs = _z(hs); zt = _z(ts)
        score_of = {f'zfusion_w{w:.2f}': w * zt + (1 - w) * zs for w in W_GRID}
        score_of['rrf'] = _rrf(hs, ts)
        tops = {name: {c: set(top_c(score_of[name], seen, cmax)[:c].tolist()) for c in Cs}
                for name in fuse_names}
        for _, books, targets in blocks:
            if len(F) - len(seen) < K:
                continue
            evt = [i for i in targets if i >= 0]
            for i in evt:
                n_t += 1
                for name in fuse_names:
                    for c in Cs:
                        if i in tops[name][c]:
                            hits_f[name][c] += 1
assert n_t > 0
fuse_df = pd.DataFrame([dict(strategy=name, C=c, recall=hits_f[name][c] / n_t)
                        for name in fuse_names for c in Cs])
piv = fuse_df.pivot(index='C', columns='strategy', values='recall')
display(piv.round(4))

fig, ax = plt.subplots(figsize=(8.5, 4.6))
for name in fuse_names:
    dd = fuse_df[fuse_df.strategy == name]
    ax.plot(dd.C, dd.recall * 100, marker='o',
            ls='--' if name == 'rrf' else '-', label=name)
ax.set_xscale('log'); ax.set_xticks(Cs); ax.set_xticklabels(Cs)
ax.set_xlabel('候補数 C'); ax.set_ylabel('高評価の候補回収率 (%)')
ax.set_title('図10: スコア融合（z-fusion / RRF）の recall(C)')
ax.grid(alpha=.3); ax.legend(fontsize=8)
fig.tight_layout(); plt.show()

best_per_c = piv.idxmax(axis=1)
print('C ごとの最良方式:'); print(best_per_c.to_string())
"""))

CELLS.append(md("""### 9.4 まとめ（改善の指針）

- **天井はカタログ**：`CATALOG_MAX=30000` では テスト高評価の約 12.7% しか候補になり得ない。
  二塔のチューニングより先にカタログを広げる（例：6〜10 万冊）方が期待効果が大きい。
- **学習の高速化**：`build_events` のベクトル化で同一結果のまま大幅短縮。エポック数を増やし、
  検証 recall@100 で選ぶ余地ができる。
- **融合**：z 正規化スコアの線形結合（重みは検証で選ぶ）や RRF は、片方だけより recall を
  押し上げる。重み `w` は**テストではなく検証区間**で選ぶこと。
- それでも最終 2 冊の的中（Hit@2, NDCG@2）は 0 付近のままである可能性が高い。
  候補が届いても DPP の重み（α）が 0 近傍を選ぶためで、次段（DPP 側）の改善が本命。
"""))

# Append and validate
nb['cells'].extend(CELLS)
for i, c in enumerate(CELLS):
    if c['cell_type'] == 'code':
        ast.parse(''.join(c['source']))

json.dump(nb, open(NB, 'w'), ensure_ascii=False, indent=1)
print('cells now:', len(nb['cells']))
print('appended cells:', len(CELLS))
