# 図1: (a) 区間ごとのレビュー件数, (b) レーティング分布, (c) 利用者あたりレビュー数, (d) 時系列配置
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(11.5, 7))
(ax1, ax2), (ax3, ax4) = axes

names = ['train', 'validation', 'test']
counts = [source_counts['train'], source_counts['validation'], source_counts['test']]
ax1.bar(names, counts, color=['#3d7e7a', '#a07c40', '#a86343'])
for i, n in enumerate(counts):
    ax1.text(i, n, f'{n:,}', ha='center', va='bottom', fontsize=9)
ax1.set_title('(a) 区間ごとのレビュー件数'); ax1.set_ylabel('rows')

r = pd.concat([train.rating, val.rating, test.rating])
ax2.hist(r, bins=np.arange(.5, 6, 1), color='#3d7e7a', rwidth=.9)
ax2.set_title('(b) レーティング分布（全3区間）'); ax2.set_xlabel('rating')

upu = pd.concat([train, val, test]).groupby('user_id').size()
ax3.hist(np.log10(upu.clip(lower=1)), bins=40, color='#a07c40', rwidth=.9)
ax3.set_title(f'(c) 利用者あたりレビュー数（log10, n={len(upu):,}人）')
ax3.set_xlabel('log10(rows per user)')

ax4.axvspan(train.timestamp.min(), train.timestamp.max(), color='#3d7e7a', alpha=.25, label='train')
ax4.axvspan(val.timestamp.min(), val.timestamp.max(), color='#a07c40', alpha=.25, label='val')
ax4.axvspan(test.timestamp.min(), test.timestamp.max(), color='#a86343', alpha=.25, label='test')
ax4.set_yticks([]); ax4.legend()
ax4.set_title('(d) 区間の時間配置（絶対時刻, リーク禁止）')
ax4.ticklabel_format(axis='x', style='plain')

fig.suptitle('図1: データ概観', fontsize=11)
fig.tight_layout(); plt.show()

display(pd.DataFrame([source_counts]))
print(f'レーティング 4点以上（高評価の定義 POS={POS}）の割合: {(r >= POS).mean():.4f}')
print(f'利用者あたりレビュー数: 中央値 {upu.median():.0f}, 上四分位 {upu.quantile(.75):.0f}, 最大 {upu.max()}')