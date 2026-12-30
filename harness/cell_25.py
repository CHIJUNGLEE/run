if 'result' not in globals():
    raise RuntimeError('先に §6 の主実験を実行してください')

orig_ranked = ranked_candidates
def make_tt_candidate_fn(cap):
    def ranked_candidates(history, seen, extra=()):
        blocked = set(seen) | set(extra)
        r = (np.clip(tt_state_scores(history), -1, 1) + 1) / 2  # コサイン→[0,1]
        cand = top_c(r, blocked, cap)
        return cand, r[cand]
    return ranked_candidates

result_tt = result_tt2 = None
try:
    ranked_candidates = make_tt_candidate_fn(M)
    result_tt, cov_tt, audit_tt = replay(past, test, TEST_USERS, SEED + 2, params)
    summary_tt = summarize(result_tt, cov_tt); ci_tt = paired_ci(result_tt)
    if len(F) > M:
        ranked_candidates = make_tt_candidate_fn(min(2 * M, len(F)))
        result_tt2, cov_tt2, audit_tt2 = replay(past, test, TEST_USERS, SEED + 2, params)
        summary_tt2 = summarize(result_tt2, cov_tt2)
finally:
    ranked_candidates = orig_ranked  # 復元を忘れない

parts = [summary.assign(candidate_source=f'original(M={M})')]
if result_tt is not None: parts.append(summary_tt.assign(candidate_source=f'two_tower(M={M})'))
if result_tt2 is not None: parts.append(summary_tt2.assign(candidate_source=f'two_tower(M={min(2*M, len(F))})'))
replay_cmp = pd.concat(parts, ignore_index=True)
cols = ['candidate_source', 'policy', 'hits', 'hit', 'ndcg', 'slate_ild',
        'target_in_candidates', 'catalog_coverage']
display(replay_cmp[cols])
if result_tt is not None:
    display(ci_tt)

# 図8: 候補生成別の比較（関連度順ポリシーの3指標 + 全体の候補回収率）。
metrics = [('hit', 'Hit@2'), ('ndcg', 'NDCG@2'), ('target_in_candidates', '高評価→候補内'), ('slate_ild', 'ILD')]
fig, ax = plt.subplots(figsize=(9, 4.2))
width = .25
xs = np.arange(len(metrics))
for k, (src_name, label, color) in enumerate([
        (f'original(M={M})', '現行候補', '#4d5970'),
        (f'two_tower(M={M})', '二塔 (M=100)', '#3d7e7a'),
        (f'two_tower(M={min(2*M, len(F))})', '二塔 (M=200)', '#a86343')]):
    row = replay_cmp[(replay_cmp.candidate_source == src_name) & (replay_cmp.policy == 'relevance')]
    if row.empty:
        continue
    vals = [float(row[m].iloc[0]) for m, _ in metrics]
    ax.bar(xs + (k - 1) * width, vals, width, label=label, color=color)
ax.set_xticks(xs); ax.set_xticklabels([lab for _, lab in metrics])
ax.set_title('図8: 候補生成の差が指標に与える影響（関連度順ポリシー）')
ax.legend(); ax.grid(alpha=.3, axis='y')
fig.tight_layout(); plt.show()

if result_tt is not None:
    b0 = float(summary[summary.policy == 'relevance'].target_in_candidates.iloc[0])
    t0 = float(summary_tt[summary.policy == 'relevance'].target_in_candidates.iloc[0])
    print(f'候補段階の回収率（関連度順）: 現行 {b0:.4f} → 二塔 {t0:.4f}')
    print('注意: α は現行候補の検証で選んだ設定を流用しており r の尺度が微妙に異なる。')
    print('      したがって「α の水準比較」ではなく「候補生成の差」の比較として読む。')