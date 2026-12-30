# 図3: ファネル（関連度順の集計）。§8 の recall(C) は「②→③の壁」を狙う。
rel = summary[summary.policy == 'relevance'].iloc[0]
funnel = [('① 高評価レビュー', int(rel.positive_reviews)),
          ('② 学習カタログ内', int(rel.positive_reviews * rel.target_in_catalog)),
          ('③ 候補M冊内', int(rel.positive_reviews * rel.target_in_candidates)),
          ('④ 最終2冊に的中', int(rel.hits))]

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
(ax1, ax2) = axes
bars = ax1.bar([f[0] for f in funnel], [f[1] for f in funnel],
               color=['#4d5970', '#3d7e7a', '#a07c40', '#a86343'])
for b, (_, n) in zip(bars, funnel):
    ax1.text(b.get_x() + b.get_width() / 2, n, f'{n:,}', ha='center', va='bottom', fontsize=9)
ax1.set_title(f'図3(a): 高評価のファネル（関連度順, {MODE}）')
ax1.set_ylabel('件数')

ax2.hist(result.change, bins=40, color='#3d7e7a', rwidth=.9)
ax2.axvline(result.change.mean(), color='#a86343', ls='--',
            label=f'平均 {result.change.mean():.3f}')
ax2.set_title('図3(b): 状態ゲート d_t の分布（テスト再生全体）')
ax2.set_xlabel('d_t（履歴変化, 0=変化なし〜1=最大）'); ax2.legend()
fig.tight_layout(); plt.show()

print('ファネル:', ' → '.join(f'{lab} {n:,}' for lab, n in funnel))
print(f'候補段階まで届く率: {funnel[2][1] / funnel[0][1]:.4f}（= summary.target_in_candidates[relevance]）')
print('→ ④をどれだけ工夫しても ③に届いた分しか当てられない。ここを広げるのが第1段。')