def fit_catalog(train):
    counts = (train.groupby('parent_asin').size().rename('n').reset_index()
              .sort_values(['n', 'parent_asin'], ascending=[False, True]).iloc[:CATALOG_MAX])
    ids = counts.parent_asin.tolist(); ix = {a: i for i, a in enumerate(ids)}
    d = train[train.parent_asin.isin(ix)]
    u = pd.factorize(d.user_id, sort=True)[0]; i = d.parent_asin.map(ix).to_numpy(dtype=int)
    X = csr_matrix((np.ones(len(d), np.float32), (u, i)), shape=(int(u.max()) + 1, len(ids)))
    d_model = min(DIM, min(X.shape) - 1)
    assert d_model >= 2 and len(ids) >= Q, '学習カタログが小さすぎます'
    with threadpool_limits(limits=1):
        svd = TruncatedSVD(d_model, n_iter=5, random_state=SEED).fit(X)
    z = svd.components_.T.copy()
    norms = np.linalg.norm(z, axis=1)
    good = norms > 1e-10
    z = z[good] / norms[good, None]; ids = np.asarray(ids)[good]
    pop = np.log1p(counts.n.to_numpy()[good]); pop /= pop.max()
    assert len(ids) >= Q and np.isfinite(z).all()
    return {a: i for i, a in enumerate(ids)}, z.astype('float32'), pop.astype('float32')

ix, F, pop = fit_catalog(train)
print('学習カタログ冊数・潜在次元:', F.shape)

# 図2: 人気分布（上位カットの効果の確認）。
fig, ax = plt.subplots(figsize=(7, 3.6))
cn = train[train.parent_asin.isin(ix)].groupby('parent_asin').size().sort_values(ascending=False).to_numpy()
ax.plot(np.arange(1, len(cn) + 1), cn, color='#3d7e7a')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('書籍の人気順位'); ax.set_ylabel('レビュー数')
ax.set_title(f'図2: 学習カタログの人気分布（n={len(cn):,}冊, 上位{CATALOG_MAX}件で切断）')
ax.grid(alpha=.3); fig.tight_layout(); plt.show()