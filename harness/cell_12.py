def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-12)

def change(history):
    if len(history) < 2: return 0.
    now = F[history[-1]]; past = F[history[-6:-1]].mean(axis=0)
    if np.linalg.norm(past) < 1e-10: return 0.
    return float(np.clip(1 - now @ unit(past), 0, 1))

def ranked_candidates(history, seen, extra=()):
    p = unit(F[history[-20:]].mean(axis=0)) if history else np.zeros(F.shape[1])
    r = .85 * (1 + F @ p) / 2 + .15 * pop
    blocked = seen.union(extra)
    if blocked: r[np.fromiter(blocked, dtype=int)] = -np.inf
    finite = np.flatnonzero(np.isfinite(r)); n = min(M, len(finite))
    if not n: return finite, r[finite]
    scores = r[finite]; cut = np.partition(scores, len(scores) - n)[len(scores) - n]
    above = finite[scores > cut]; ties = finite[scores == cut][:n - len(above)]
    cand = np.r_[above, ties]; cand = cand[np.lexsort((cand, -r[cand]))]
    return cand, r[cand]

def greedy(L, k, trace=False):
    k = min(k, len(L)); g = L.diagonal().copy(); C_ = np.zeros((k, len(L))); picked = []; logs = []
    for h in range(k):
        j = int(g.argmax()); pivot = float(g[j]); before = g.copy() if trace else None
        if pivot <= 1e-13 or not np.isfinite(pivot):
            raise ArithmeticError('DPPの有効ピボット不足：核・正則化・重みを確認')
        v = L[j] - C_[:h, j] @ C_[:h]
        C_[h] = v / np.sqrt(pivot)
        picked.append(j); g -= C_[h] ** 2
        g[picked] = -np.inf
        if trace: logs.append((j, before, v.copy(), C_[h].copy(), g.copy()))
    return (picked, logs) if trace else picked

# 検算: 手計算例と非直交例で、各段のピボット＝行列式比であることを確認する。
L0 = np.array([[16, 0, 2 * np.sqrt(2)], [0, 4, np.sqrt(2)], [2 * np.sqrt(2), np.sqrt(2), 1]])
p0, tr0 = greedy(L0, 2, True)
assert p0 == [0, 1] and np.allclose([tr0[0][4][2], tr0[1][4][2]], [.5, 0])
assert np.allclose([tr0[0][1][0], tr0[1][1][1]], [16, 4])
rng_check = np.random.default_rng(103)
A = rng_check.normal(size=(8, 4)); L_check = A @ A.T + .1 * np.eye(len(A))
sel_check, tr_check = greedy(L_check, 5, True)
chosen_check = []; det_check = 1.
for j, before, _, _, _ in tr_check:
    for other in set(range(len(A))) - set(chosen_check):
        idx = chosen_check + [other]
        np.testing.assert_allclose(before[other], np.linalg.det(L_check[np.ix_(idx, idx)]) / det_check)
    chosen_check.append(j); det_check = np.linalg.det(L_check[np.ix_(chosen_check, chosen_check)])
print('検算OK: greedy の各段ピボット = 行列式比（手計算例・非直交例）')

def kernel(cand, r, alpha):
    f = F[cand].astype(float); sim = f @ f.T
    sim.flat[::len(cand) + 1] += RIDGE
    q = np.exp(.5 * alpha * (r.astype(float) - max(r)))
    return sim * np.outer(q, q)

def select(cand, r, params, d, k):
    if params is None: return cand[:k], np.nan
    lo, hi = params; alpha = hi - (hi - lo) * d
    selected = greedy(kernel(cand, r, alpha), k)
    return cand[np.asarray(sorted(selected))], alpha  # candは関連度降順

def ild(ids):
    Z = F[ids].astype(float); i, j = np.triu_indices(len(Z), 1)
    return float(np.mean(1 - np.clip((Z @ Z.T)[i, j], -1, 1))) if len(i) else np.nan

def episodes(past, window, cap, seed):
    p = past[past.parent_asin.isin(ix)].sort_values(['timestamp', 'parent_asin'])
    eligible = sorted(set(p.groupby('user_id').size().loc[lambda x: x >= MIN_HISTORY].index)
                      & set(window.user_id.unique()))
    chosen = set(np.random.default_rng(seed).permutation(eligible)[:cap])
    histories = {u: [ix[a] for a in g.parent_asin] for u, g in p[p.user_id.isin(chosen)].groupby('user_id')}
    audit = dict(window_users=int(window.user_id.nunique()), window_rows=len(window),
                 eligible_users=len(eligible), sampled_users=len(chosen),
                 history_excluded_rows=int((~window.user_id.isin(eligible)).sum()),
                 sampling_excluded_rows=int((window.user_id.isin(eligible) & ~window.user_id.isin(chosen)).sum()),
                 cap_excluded_rows=0, candidate_short_rows=0, evaluated_rows=0)
    for u, g in window[window.user_id.isin(chosen)].sort_values(['timestamp', 'parent_asin']).groupby('user_id'):
        blocks = []
        for j, (ts, b) in enumerate(g.groupby('timestamp', sort=False)):
            if j >= MAX_GROUPS: audit['cap_excluded_rows'] += len(b); continue
            books = [ix.get(a, -1) for a in b.parent_asin]
            targets = [i for i, rr in zip(books, b.rating) if rr >= POS]
            blocks.append((int(ts), books, targets))
        yield u, histories[u], blocks, audit
    assert audit['window_rows'] == sum(audit[k] for k in ('history_excluded_rows', 'sampling_excluded_rows',
                                  'cap_excluded_rows', 'candidate_short_rows', 'evaluated_rows'))
    if not chosen: raise ValueError('対象利用者がいません')

def measure(slate, targets, cand):
    valid = {i for i in targets if i >= 0}; bits = np.isin(slate, list(valid))
    w = 1 / np.log2(np.arange(2, 2 + len(slate)))
    n = len(targets)
    return dict(pos=n, hits=int(bits.sum()), hit=int(bits.any()),
                ndcg=float(bits @ w / w[:min(n, len(w))].sum()) if n else np.nan,
                retrieved=len(valid.intersection(cand)), in_catalog=len(valid), ild=ild(slate))

def replay(past, window, cap, seed, variants):
    rows = []; coverage = {name: set() for name in variants}; audit = None
    with threadpool_limits(limits=1):
        for uid, history, blocks, audit in episodes(past, window, cap, seed):
            seen = set(history); h = history.copy()
            for j, (ts, books, targets) in enumerate(blocks):
                if len(F) - len(seen) < K:
                    audit['candidate_short_rows'] += len(books)
                else:
                    audit['evaluated_rows'] += len(books)
                    d = change(h)
                    cand, r = ranked_candidates(h, seen)
                    for name, params_v in variants.items():
                        start = time.perf_counter_ns()
                        slate, alpha = select(cand, r, params_v, d, K)
                        ms = (time.perf_counter_ns() - start) / 1e6
                        assert len(slate) == len(set(slate)) == K and not seen.intersection(slate)
                        coverage[name].update(slate.tolist())
                        rows.append(dict(user=uid, ts=ts, policy=name, change=d, alpha=alpha,
                                         ms=ms, **measure(slate, targets, cand)))
                new = [i for i in books if i >= 0 and i not in seen]
                h.extend(new); seen.update(new)
    if not rows: raise ValueError('比較可能な評価時点がありません')
    df = pd.DataFrame(rows)
    assert df.groupby(['user', 'ts']).size().eq(len(variants)).all()
    return df, coverage, audit

print('現行方式の部品定義OK: ranked_candidates / greedy(検算済) / kernel / select / episodes / measure / replay')