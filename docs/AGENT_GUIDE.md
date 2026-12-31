# AGENT_GUIDE — 別の AI エージェントが作業を続けるための手順書

## 0. 最初に読む順番
1. `README.md`（ストーリーと全体像）
2. `docs/FINDINGS.md`（数値の正本。**ここに無い数値は信用しない**）
3. `docs/LIMITATIONS.md`（次の仕事の候補）
4. `docs/CODE_MAP.md`（ファイル・関数・キャッシュキーの地図）

## 1. 環境
- 作業ディレクトリ: `/home/user/webapp`（Bash は必ず `cd /home/user/webapp && ...`）
- Python 3.12 / numpy, pandas, scipy, scikit-learn, matplotlib, nbformat
- 2 コア CPU・GPU なし。**1 ステップ ≈ 0.85 ms**（kernel+greedy、M=100）。
  全 eligible の 1 パス（15 変種）≈ 3 分。見積りに使うこと。
- 実データは `amazon_books_dpp/Books.csv.gz`（約 600MB）。git 管理外。

## 2. すぐ動かすための 3 コマンド
```bash
cd /home/user/webapp
python3 harness/base_run.py                     # 初回のみ: base.pkl を作る（約1分+DL）
python3 -c "from harness.core.context import load_context; NS=load_context(); print(sorted(NS)[:10])"
python3 harness/smoke/smoke_section13.py        # 1 節の再現確認（約 7 分）
```

## 3. 共通基盤（`harness/core/`）
| ファイル | 役割 |
|---|---|
| `paths.py` | **唯一のパス定義**。`ROOT`, `CACHE`, `NOTEBOOK`, `CELLS`。ここ以外でパスを書かない |
| `runner.py` | `run_cells([2,4,12], ns)` — ノートブックのコードセル（`cells/cell_XX.py`）を実行 |
| `context.py` | `load_context()` — `cache/base.pkl` を読み、セル 2/4/12 を再実行して名前空間を返す |
| `mrr_tools.py` | `greedy_order`, `kernel_z`, `mrr_replay`, `summarise`, `cluster_boot`（§13 の部品） |

`load_context()` が返す主なキー（96 個）:
`train, val, test, past, ix, F, pop, K, M, SEED, FIX_GRID, DYN_GRID, ILD_WEIGHT, RIDGE,
ranked_candidates, kernel, greedy, select, change, ild, episodes, measure, replay,
result, summary, ci, grid, params, val_audit, test_audit, val_variants`。

## 4. 典型的な作業パターン
### (a) 新しい実験を足す
1. `harness/experiments/exp_<name>.py` を作る
2. 先頭は：
```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.core.context import load_context
from harness.core.paths import CACHE
NS = load_context()
```
3. 結果は `CACHE / '<name>.json'`（または .csv/.pkl）に書く
4. 検証で選び、**テストは一度だけ** 触る（このリポジトリの不変条件）
5. ブートストラップは利用者クラスタ（`harness.core.mrr_tools.cluster_boot`）

### (b) ノートブックに節を足す
1. `harness/builders/add_section<N>.py` をコピーして使う（`md()` / `code()` でセルを作り、
   `ast.parse` で検証し、`json.dump(..., ensure_ascii=False, indent=1)`）
2. 出来たセルに対応する `harness/smoke/smoke_section<N>.py` を作る
   （`load_context()` → `NB` のコードセルから `# <N>.` で始まるものを抽出 → exec）
3. `python3 harness/smoke/smoke_section<N>.py` が `PASSED` を出すまで直す

### (c) 数値の確認
```bash
python3 -c "import json;d=json.load(open('harness/cache/exp_mrr_test.json'));print(d['test_full']['mrr'])"
```

## 5. 守るべき不変条件（プロトコル）
- **リーク禁止**：学習区間のみ。カタログは train のみ。`val` は選択のみ、`test` は 1 回だけ。
- **検証→テストの 1 回**：グリッド選択・指標設計は val で。test を覗いて選ばない。
- **利用者クラスタ**：ブートストラップは `user` 単位（同一利用者の複数時点を独立扱いしない）。
- **assert で検算**：`episodes` には行数の会計 assert がある。壊したら直す。
- **`MODE="BOOKS"` が正**。SMOKE は機械確認用。

## 6. 落とし穴（過去に踏んだもの）
- `greedy` は有効ピボットが足りないと `ArithmeticError`。z スケールは ±3 に clip（§11）。
- `reduce` で `exp` を隠すと二項テールが壊れる（名前空間 `NS` は広い）。変数名に注意。
- `episodes` を使う自作ループは `audit['evaluated_rows'] += len(books)` を忘れない（assert で落ちる）。
- `XT.dot(v)` と `X.dot(v)` の次元（XT は items×users）。
- 空の `cand` / 近い重複は `top_*` のタイ順で安定。

## 7. 現在の状態（最終更新）
- ノートブック 68 セル（§1..§13）。§9–§13 は `builders/` から生成。
- キャッシュ済み結果：`diag_power.json`, `exp_alpha.json`, `exp_audit.json`, `exp_cooc*.json`,
  `exp_final.json`, `exp_union.json`, `exp_mrr_val.json`, `exp_mrr_test.json`。
- 全 smoke（10,11,12,13）PASSED。
- 未着手：`docs/LIMITATIONS.md` §B の 1–9。
