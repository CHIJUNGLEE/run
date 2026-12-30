# 図6: 学習後のアイテム埋め込みの 2 次元 PCA（人気上位/下位で色分け）。
rng_pca = np.random.default_rng(SEED)
samp = rng_pca.choice(len(model.E), size=min(2000, len(model.E)), replace=False)
p2 = PCA(n_components=2, random_state=SEED).fit_transform(model.E[samp])
pop_s = pop[samp]
thr = np.quantile(pop_s, .8)
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.scatter(p2[pop_s <= thr, 0], p2[pop_s <= thr, 1], s=6, alpha=.45, color='#4d5970', label='人気 下位80%')
ax.scatter(p2[pop_s > thr, 0], p2[pop_s > thr, 1], s=8, alpha=.7, color='#a86343', label='人気 上位20%')
ax.set_title(f'図6: 学習後のアイテム塔 E の 2次元PCA（{len(samp):,}冊サンプル）')
ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); plt.show()