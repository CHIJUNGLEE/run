val_variants = {**{f'fixed_{i}': (a, a) for i, a in enumerate(FIX_GRID)},
                **{f'dynamic_{i}': p for i, p in enumerate(DYN_GRID)}}
v, _, val_audit = replay(train, val, VAL_USERS, SEED + 1, val_variants)
grid = v.groupby('policy').agg(ndcg=('ndcg', 'mean'), ild=('ild', 'mean'))
grid['objective'] = grid.ndcg + ILD_WEIGHT * grid.ild
assert grid.objective.notna().all(), '検証高評価がありません'
best = {f: grid.loc[grid.index.str.startswith(f), 'objective'].idxmax() for f in ('fixed', 'dynamic')}
params = {'relevance': None, **{f: val_variants[name] for f, name in best.items()}}
display(grid); print('検証で確定:', params)
past = pd.concat([train, val], ignore_index=True)
result, cov, test_audit = replay(past, test, TEST_USERS, SEED + 2, params)
assert result[result.pos > 0].shape[0] > 0, 'テスト高評価がありません'

def summarize(df, cov):
    out = []
    for name, g in df.groupby('policy', sort=False):
        p = g[g.pos > 0]; denom = p.pos.sum()
        out.append(dict(policy=name, users=g.user.nunique(), steps=len(g), positive_steps=len(p),
                        positive_reviews=int(denom), hits=int(p.hits.sum()), hit=p.hit.mean(),
                        recall=p.hits.sum() / denom if denom else np.nan, ndcg=p.ndcg.mean(),
                        target_in_catalog=p.in_catalog.sum() / denom if denom else np.nan,
                        target_in_candidates=p.retrieved.sum() / denom if denom else np.nan,
                        slate_ild=g.ild.mean(), catalog_coverage=len(cov[name]) / len(F),
                        alpha_std=g.alpha.std()))
    return pd.DataFrame(out)

def paired_ci(df):
    # 利用者単位のペア・ブートストラップ。dynamic と各基準方式の差の区間。
    rng = np.random.default_rng(SEED + 3); out = []
    for base in ('relevance', 'fixed'):
        for col in ('hit', 'ndcg', 'ild'):
            dd = df[df.pos > 0] if col != 'ild' else df
            w = dd.pivot(index=['user', 'ts'], columns='policy', values=col)
            delta = (w['dynamic'] - w[base]).groupby(level='user').agg(['sum', 'count']).to_numpy()
            draws = []
            if len(delta) > 1:
                for _ in range(B):
                    s, c = delta[rng.integers(len(delta), size=len(delta))].sum(axis=0)
                    draws.append(s / c)
            low, high = np.quantile(draws, [.025, .975]) if draws else (np.nan, np.nan)
            out.append(dict(comparison=f'dynamic-minus-{base}', metric=col, users=len(delta),
                            difference=delta[:, 0].sum() / delta[:, 1].sum(), lo=low, hi=high))
    return pd.DataFrame(out)

summary = summarize(result, cov); ci = paired_ci(result)
display(summary); display(ci)