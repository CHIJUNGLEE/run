lines = ['— 第1段（二塔検索）の自動サマリ —', f'モード: {MODE} / 採用エポック: {best_epoch} / 検証recall@100: {best_val:.4f}']
lines.append(f'[ファネル] 高評価 {funnel[0][1]:,} → カタログ内 {funnel[1][1]:,} → 候補内 {funnel[2][1]:,} → 的中 {funnel[3][1]:,}')
h100 = float(recall_by_C[(recall_by_C.source == "heuristic") & (recall_by_C.C == M)].recall.iloc[0])
t100 = float(recall_by_C[(recall_by_C.source == "two_tower") & (recall_by_C.C == M)].recall.iloc[0])
u100 = float(recall_by_C[(recall_by_C.source == "union") & (recall_by_C.C == M)].recall.iloc[0])
lines.append(f'[recall(C={M})] 現行 {h100:.4f} / 二塔 {t100:.4f} / 和集合 {u100:.4f}')
if len(Cs) > 1:
    cmax = max(Cs)
    hmax = float(recall_by_C[(recall_by_C.source == "heuristic") & (recall_by_C.C == cmax)].recall.iloc[0])
    tmax = float(recall_by_C[(recall_by_C.source == "two_tower") & (recall_by_C.C == cmax)].recall.iloc[0])
    lines.append(f'[recall(C={cmax})] 現行 {hmax:.4f} / 二塔 {tmax:.4f} ← C を広げたときの上限の目安')
if result_tt is not None:
    d_hit = float(summary_tt[summary_tt.policy == "relevance"].hit.iloc[0] - rel.hit)
    d_ndcg = float(summary_tt[summary_tt.policy == "relevance"].ndcg.iloc[0] - rel.ndcg)
    lines.append(f'[マッチド再生・関連度順] Hit@2 差 {d_hit:+.5f} / NDCG@2 差 {d_ndcg:+.5f}（現行候補との差）')
print('\n'.join(lines))

out = WORK / f'{MODE.lower()}_twotower_results'; out.mkdir(exist_ok=True)
recall_by_C.to_csv(out / 'recall_by_C.csv', index=False, encoding='utf-8-sig')
replay_cmp[cols].to_csv(out / 'replay_metrics_compare.csv', index=False, encoding='utf-8-sig')
val_curve_df.to_csv(out / 'tt_val_curve.csv', index=False, encoding='utf-8-sig')
manifest = dict(mode=MODE, input_sha256=input_sha256, tt_settings=TT_CFG, c_grid=list(Cs),
                best_epoch=int(best_epoch), best_val_recall100=float(best_val),
                targets_in_catalog=int(n_targets),
                funnel=[(lab, int(n)) for lab, n in funnel],
                test_audit=(audit_tt if result_tt is not None else None),
                m200_audit=(audit_tt2 if result_tt2 is not None else None),
                versions=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                              scipy=scipy.__version__, sklearn=sklearn.__version__),
                notes=['候補生成のみ差し替え。DPP・ゲート・指標・評価時点は主実験と同一。',
                       'alpha は現行候補の検証選択値を流用（r の尺度差に留意）。'])
(out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
print('出力先:', out)