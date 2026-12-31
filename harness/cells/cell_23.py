def top_c(scores, blocked, c):
    # ranked_candidates と同じ安定タイ破棄（書籍インデックス順で同点を決める）。
    s = np.asarray(scores, dtype=np.float64).copy()
    if len(blocked):
        s[np.fromiter(blocked, dtype=int)] = -np.inf
    finite = np.flatnonzero(np.isfinite(s)); n = min(c, len(finite))
    if not n:
        return np.array([], dtype=int)
    sc = s[finite]; cut = np.partition(sc, len(sc) - n)[len(sc) - n]
    above = finite[sc > cut]; ties = finite[sc == cut][:n - len(above)]
    cand = np.r_[above, ties]; cand = cand[np.lexsort((cand, -s[cand]))]
    return cand

def heuristic_scores(history):
    # ranked_candidates のスコア部分と同じ式。
    p = unit(F[history[-20:]].mean(axis=0)) if history else np.zeros(F.shape[1])
    return .85 * (1 + F @ p) / 2 + .15 * pop

# 監査(i): 完全一致。
for uid, history, blocks, audit in episodes(past, test, 1, SEED + 2):
    c_ref, r_ref = ranked_candidates(history, set(history))
    assert np.array_equal(c_ref, top_c(heuristic_scores(history), set(history), M))
    break
print('監査(i) OK: heuristic_scores は主実験の候補生成と同一の出力')

Enorm_tt = unit_rows(model.E).astype(np.float32)
def tt_state_scores(history):
    u = model.user_vec(np.asarray(history[-TT_CFG['max_hist']:]))
    return Enorm_tt @ u.astype(np.float32)

Cs = [c for c in (50, 100, 200, 500) if c <= len(F)]
sources = ('heuristic', 'two_tower', 'union')
hitsC = {s: {c: 0 for c in Cs} for s in sources}
n_targets = 0
with threadpool_limits(limits=1):
    for uid, history, blocks, audit in episodes(past, test, TEST_USERS, SEED + 2):
        seen = set(history)
        cmax = max(Cs)
        th = top_c(heuristic_scores(history), seen, cmax)
        ttt = top_c(tt_state_scores(history), seen, cmax)
        tops = {src: {} for src in sources}
        for c in Cs:
            tops['heuristic'][c] = set(th[:c].tolist())
            tops['two_tower'][c] = set(ttt[:c].tolist())
            tops['union'][c] = tops['heuristic'][c] | tops['two_tower'][c]
        for ts, books, targets in blocks:
            # episodes の監査assertの規則（候補不足は評価から外す）をミラーする。
            if len(F) - len(seen) < K:
                audit['candidate_short_rows'] += len(books)
                continue
            audit['evaluated_rows'] += len(books)
            evt = [i for i in targets if i >= 0]
            if not evt:
                continue
            for i in evt:
                n_targets += 1
                for src in sources:
                    for c in Cs:
                        if i in tops[src][c]:
                            hitsC[src][c] += 1
assert n_targets > 0, 'テストにカタログ内の高評価がありません'
# 監査(ii): 主実験のファネルと一致。
ref_targets = int(rel.positive_reviews * rel.target_in_catalog)
assert n_targets == ref_targets, f'高評価件数の不一致: 曲線 {n_targets} vs 主実験 {ref_targets}'
print(f'監査(ii) OK: カタログ内高評価 {n_targets:,} 件 = 図3(a) の②と一致')

recall_by_C = pd.DataFrame(
    [dict(source=src, C=c, hits=hitsC[src][c], targets_in_catalog=n_targets,
          recall=hitsC[src][c] / n_targets) for src in sources for c in Cs])
assert all(g.recall.is_monotonic_increasing for _, g in recall_by_C.groupby('source'))
display(recall_by_C)

# 図7: recall(C) 曲線。
fig, ax = plt.subplots(figsize=(7.5, 4.4))
for src, label in [('heuristic', '現行（関連度85%+人気15%）'),
                   ('two_tower', '二塔検索（学習）'),
                   ('union', '現行 ∪ 二塔')]:
    dd = recall_by_C[recall_by_C.source == src]
    ax.plot(dd.C, dd.recall * 100, marker='o', label=label)
ax.set_xscale('log'); ax.set_xticks(Cs); ax.set_xticklabels(Cs)
ax.set_xlabel('候補数 C'); ax.set_ylabel('高評価の候補回収率 (%)')
ax.set_title(f'図7: 候補回収曲線 recall(C)（テスト・カタログ内高評価 {n_targets:,}件）')
ax.grid(alpha=.3); ax.legend()
fig.tight_layout()
plt.show()