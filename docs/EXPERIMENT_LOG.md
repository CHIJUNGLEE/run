# EXPERIMENT_LOG — 実験の履歴（何を・なぜ・結果・再現）

時系列。すべて `MODE="BOOKS"`, `SEED=42`。数値の正本は `docs/FINDINGS.md`。
キャッシュは `harness/cache/`（git 管理外）。

| 節 | 問い | スクリプト | 主な成果物 |
|---|---|---|---|
| §9 | 前処理が遅すぎる | `experiments/bench_prep.py` | ベクトル化 `build_events_fast` |
| §10.1–10.2 | Hit@2 は偶然か | `experiments/diag_power.py` | `diag_power.json` |
| §10.3 | カタログは足りているか | `experiments/exp_audit.py` | `exp_audit.json` |
| §10.4–10.5 | 履歴の古い部分をどう扱うか | `experiments/exp_final.py` | `exp_final.json`, `res_decay.pkl` |
| §11.1 | α のスケールは正しいか | `experiments/exp_alpha.py` | `exp_alpha.json`, `res_alpha.pkl` |
| §11.2 | 共起の方が候補検索が強いのでは | `experiments/exp_cooc.py`, `exp_cooc2.py` | `exp_cooc*.json`, `res_cooc.pkl` |
| §12 | 候補を足すとどうなるか | `experiments/exp_union.py` | `exp_union.json` |
| §13 | 目的を MRR にしたら選択は変わるか | `experiments/exp_mrr.py`, `exp_mrr_test.py` | `exp_mrr_val.json`, `exp_mrr_test.json`, `test_mrr*.pkl`, `test_mrr_boot.csv` |
| §8 参考 | 二塔検索の水準 | `experiments/run_section8.py`, `profile_step.py` | ノートブック §8 の既存結果 |
| §11.1 再計測 | α 掃引を JSON 化 | `experiments/exp_alpha_sweep.py` | `exp_alpha_sweep.json` |
| §15 | 論文用の図表は足りているか | `experiments/exp_figdata.py`, `figures/make_figures.py` | `fig_data.json`, `docs/figures/fig15_*.png`（8）, `docs/tables/table*.csv`（9） |

## 再現手順（1 本ずつ）
```bash
cd /home/user/webapp
python3 harness/base_run.py                       # 初回のみ base.pkl
python3 harness/experiments/exp_mrr.py            # 検証（全 eligible, 15 変種 ≈3分）
python3 harness/experiments/exp_mrr_test.py       # テスト（1回だけ）
python3 harness/smoke/smoke_section13.py          # ノートブック §13 の再実行

# 図表（§15）
python3 harness/experiments/exp_alpha_sweep.py    # α 掃引の再計測（2.8 秒・任意）
python3 harness/experiments/exp_figdata.py        # fig_data.json（2.3 秒）
python3 harness/figures/make_figures.py           # 図 8 枚 + 表 9 本（4 秒）
python3 harness/smoke/smoke_section15.py          # 図表の合否（4 秒）
```
`harness/cli.py list` で一覧、`harness/cli.py show <json> <key>` で数値確認。

## 不変条件（破らない）
- 学習区間のみ参照（リーク禁止）。カタログは train のみ。
- val で選択 → test は学習後 **1 回だけ**。
- ブートストラップは利用者クラスタ（`cluster_boot`）。
- 主指標は MRR（`§13`）。Hit@2 は検定力 20% で補助指標。
