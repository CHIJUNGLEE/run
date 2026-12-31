# CODE_MAP — ファイル・関数・キャッシュの地図

## ディレクトリ
```
README.md                     ストーリーと全体像
docs/                         FINDINGS / LIMITATIONS / EXPERIMENT_LOG / CODE_MAP / AGENT_GUIDE / THESIS_OUTLINE
Amazon_Books_DynamicDPP_第1段_整理版.ipynb   本体（§1..§13, 68 セル）
harness/
  base_run.py                 初回: セル2,4,6,8,10,12,14 を実行し cache/base.pkl
  cli.py                      一覧・数値確認・smoke 起動
  core/  paths.py runner.py context.py mrr_tools.py
  cells/ cell_02.py .. cell_32.py      ノートブックのコードセルを逐語コピー（検証用）
  experiments/                検証・テストの実行スクリプト（結果は cache/ へ）
  builders/                   add_sectionN.py — ノートブックへ §N を追記
  smoke/                      smoke_sectionN.py — §N を再実行して合否
  cache/                      base.pkl と *.json/.pkl/.csv/.npy（git 管理外）
```

## 中核の定義（ノートブック §5, `harness/cells/cell_12.py`）
| 名前 | 意味 |
|---|---|
| `F`, `pop` | 書籍埋め込み (29,888×48, L2 正規化) と普及度 |
| `ranked_candidates` | 候補生成 M=100: `r=.85*(1+F@p)/2+.15*pop` |
| `kernel(cand, r, alpha)` | cosine + `RIDGE`, `q=exp(.5*alpha*(r-max r))`, `L=sim*outer(q,q)` |
| `greedy(L, K)` | 行列式比の貪欲 MAP |
| `select(cand, r, params, d, K)` | `alpha=hi-(hi-lo)*d` で kernel→greedy |
| `change(history)` | 変化ゲート d ∈ [0,1] |
| `ild(ids)` | 多様性（1 − 平均類似度） |
| `episodes(past, window, cap, seed)` | 評価時点の生成。行会計 assert つき |
| `measure(slate, targets, cand)` | hit / ndcg / ild / retrieved / in_catalog |
| `replay(...)` | 時点を回して集計 |

## §13 追加部品（`harness/core/mrr_tools.py` と notebook §13.1）
| 名前 | 意味 |
|---|---|
| `greedy_order(L)` | DPP 核の完全貪欲順序（MRR 用の順位） |
| `kernel_z(kernel, cand, r, alpha)` | 候補内 r を z 標準化（±3 clip）したカーネル。α スケール病理の修正 |
| `mrr_replay(NS, ...)` | 変種ごとに MRR / MRR_cond / reach / hit / ILD を集計 |
| `summarise(df, ild_weight)` | 検証グリッドの目的計算 |
| `cluster_boot(df, a, b, col, Bn, seed)` | 利用者クラスタ・ブートストラップ（B=1000） |
`MRR = reach × MRR_cond`（reach は候補生成、MRR_cond は DPP 選択の質）。

## キャッシュ（`harness/cache/`）
- `base.pkl` — 前処理済み名前空間（97MB, 18 キー）
- `diag_power.json` — Hit@2 の検定力と二項検定
- `exp_audit.json` — 目的の ILD 寄与率、カタログ天井
- `exp_final.json`, `res_decay.pkl` — recency decay の検証・テスト
- `exp_alpha.json`, `res_alpha.pkl` — α スケール病理と z 標準化
- `exp_cooc*.json`, `res_cooc.pkl`, `exp_cooc*.csv` — 共起検索
- `exp_union.json` — 候補集合の合成（svd / cooc / blend / union）
- `exp_mrr_val.json`, `val_mrr*.pkl` — §13 検証
- `exp_mrr_test.json`, `test_mrr*.pkl`, `test_mrr_boot.csv` — §13 テスト
- `full_rec.npy`, `test_rec.npy`, `val_rec.csv` — recall 系の生データ
