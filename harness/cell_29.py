import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits

# 各種パラメータの準備
Cs_hybrid = [50, 100, 200, 500]
hybrid_ratios = [0.25, 0.50, 0.75]  # ハイブリッド時のTwo-Towerの配分比率

hits_hybrid = {ratio: {c: 0 for c in Cs_hybrid} for ratio in hybrid_ratios}
n_targets_hybrid = 0

# episodesの内部アサーションを回避、または安全にエピソードを走査するために
# テスト対象ユーザーごとの履歴と評価ブロックを正しくトラッキングします
with threadpool_limits(limits=1):
    for uid, history, blocks, audit in episodes(past, test, TEST_USERS, SEED + 2):
        seen = set(history)
        cmax = max(Cs_hybrid)

        # 各ユーザーにおける初期スコア
        th_scores = heuristic_scores(history)
        tt_scores = tt_state_scores(history)

        # 単体のソート済み候補インデックス
        th_sorted = top_c(th_scores, seen, cmax)
        tt_sorted = top_c(tt_scores, seen, cmax)

        # 比率ごとに候補をあらかじめマージ
        tops_hybrid = {ratio: {} for ratio in hybrid_ratios}
        for c in Cs_hybrid:
            for ratio in hybrid_ratios:
                n_tt = int(np.round(c * ratio))
                n_h = c - n_tt
                # それぞれから割り当て分を抽出し結合
                hybrid_set = set(tt_sorted[:n_tt].tolist()) | set(th_sorted[:n_h].tolist())
                tops_hybrid[ratio][c] = hybrid_set

        for ts, books, targets in blocks:
            # 履歴数・カタログ規模に応じた評価除外条件をミラーする
            if len(F) - len(seen) < K:
                audit['candidate_short_rows'] += len(books)
                continue

            audit['evaluated_rows'] += len(books)
            evt = [i for i in targets if i >= 0]
            if not evt:
                continue
            for i in evt:
                n_targets_hybrid += 1
                for ratio in hybrid_ratios:
                    for c in Cs_hybrid:
                        if i in tops_hybrid[ratio][c]:
                            hits_hybrid[ratio][c] += 1

# 結果のデータフレーム化
hybrid_rows = []
for ratio in hybrid_ratios:
    for c in Cs_hybrid:
        hybrid_rows.append({
            'strategy': f'Hybrid (TT:{int(ratio*100)}%)',
            'C': c,
            'hits': hits_hybrid[ratio][c],
            'recall': hits_hybrid[ratio][c] / n_targets_hybrid
        })

df_hybrid = pd.DataFrame(hybrid_rows)

# 既存の単体結果 (heuristic と two_tower) もプロット比較用に整形
df_single = recall_by_C[recall_by_C.source.isin(['heuristic', 'two_tower'])].copy()
df_single['strategy'] = df_single['source'].map({'heuristic': 'Heuristic Only', 'two_tower': 'Two-Tower Only'})
df_single_clean = df_single[['strategy', 'C', 'hits', 'recall']]

# 合流
df_all_compare = pd.concat([df_single_clean, df_hybrid], ignore_index=True)
display(df_all_compare.pivot(index='C', columns='strategy', values='recall'))

# グラフ描画
fig, ax = plt.subplots(figsize=(8.5, 5))
for name, group in df_all_compare.groupby('strategy'):
    linestyle = '-' if 'Only' in name else '--'
    ax.plot(group.C, group.recall * 100, marker='o', linestyle=linestyle, label=name)

ax.set_xscale('log')
ax.set_xticks(Cs_hybrid)
ax.set_xticklabels(Cs_hybrid)
ax.set_xlabel('候補数 C')
ax.set_ylabel('高評価の候補回収率 (%)')
ax.set_title('図9: ハイブリッド候補生成におけるRecall(C)の比較')
ax.grid(alpha=.3)
ax.legend()
fig.tight_layout()
plt.show()