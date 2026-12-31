#!/usr/bin/env python3
"""ノートブックの先頭に §0（目次・ストーリー）、末尾に §14（総括）を追加する。

    python3 harness/builders/add_section0_14.py
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.core.paths import NOTEBOOK as NB  # noqa: E402

MARK = "§0 目次"
MARK14 = "§14 総括"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    src = text.strip("\n")
    ast.parse(src)                      # 壊れたコードセルを入れない
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(True),
    }


SEC0 = [
    md("""
# §0 このノートブックの読み方（目次とストーリー）

**一行で**: 「多様性（DPP）の評価は、測り方の粗さに阻まれて何も見えていなかった。
主指標を MRR に置き直し、α のスケール病理を見つけて直したら、初めて差が見えた。」

## ストーリー（4 つの転回）

1. **第1の転回 — 目的が壊れている疑い（§10.1–10.2）**
   Hit@2 は 1,500 人で 1〜3 件しか当たらない。検定力は 20.4%、80% には n=424 必要。
   しかも検証目的 `ndcg + 0.02*ild` の寄与率は 99.3% が ILD。
   → **この評価系では「関連度の犠牲」を測れない**。
2. **第2の転回 — 天井と候補生成（§9, §10.3–10.5）**
   カタログは 30k で天井 11.4%。候補生成の質が先に上限を決めている。
   recency decay の修正で recall@100 0.0911 → 0.1215 (p=0.046)。
3. **第3の転回 — α のスケール病理（§11.1）**
   候補内 r の std は 0.02–0.05 しかない。α=8 でも log q の std は 0.05。
   つまり **α は実質効いていない**。候補内 z 標準化で平均関連度 0.229 → 0.935。
4. **第4の転回 — 目的の再設計と検証（§13）**
   MRR = reach × MRR_cond に分解。ε-制約 `max ILD s.t. MRR_cond ≥ (1-ε)MRR_cond(relevance)`。
   元スケールでは選択不能（feasible が relevance のみ）→ z カーネルで z_fixed_1 を選択。
   旧目的が選んだ fixed_0 は 15 変種中 **最下位**、z_fixed_1 は MRR 同等で ILD +0.068。

## 目次

| 節 | 内容 | 主な発見 |
|---|---|---|
| §1–§3 | データと設定、時分割 | Amazon Books 5% サンプル、T1/T2 |
| §4–§5 | カタログと DPP の定義 | `kernel` / `greedy` / `select` / `change` |
| §6 | 検証とテスト（一度だけ） | 旧目的 → fixed_0 / dynamic_(0,2) |
| §7–§8 | 二塔検索（既存結果の参照） | recall@100 0.0724 → 0.1519 |
| §9 | 前処理の高速化・カタログ天井 | 天井 11.4% (30k) → 16.25% (100k) |
| §10 | 評価の監査・decay | 検定力 20.4%、ILD 寄与率 0.9931 |
| §11 | α スケール病理・共起検索 | 関連度 0.229 → 0.935、共起 recall@100 0.1695 |
| §12 | 候補集合の合成 | union 0.2024 > blend 0.1735 > cooc 0.1695 |
| §13 | **MRR 目的の再設計**（本論文の核） | MRR = reach × MRR_cond、z_fixed_1 選択 |
| §14 | 総括（発見・貢献・不足・追加実験） | 下記 |

## 読み方の指針
- **数値の正本は `docs/FINDINGS.md`**。ノートブックは「実験の記録」、docs は「主張の根拠」。
- 節は独立に再実行できる（`python3 harness/smoke/smoke_section13.py` など）。
- 検証で選び、テストは 1 回だけ。この不変条件はどの節でも守っている。
- 用語: `reach`（候補生成が正解を拾えた割合）、`MRR_cond`（拾えたときの順位の質）、
  `ILD`（多様性）、`α`（関連度と多様性の強さ）。
""")
]

SEC14 = [
    md("""
# §14 総括 — 発見・貢献・不足・追加実験

## 14.1 新発見（Dynamic DPP について分かったこと）

| ID | 発見 | 根拠 |
|---|---|---|
| F1 | Hit@2 は検定力 20.4%。1,500 人では 2 倍の差も検出できない | §10.1 |
| F2 | 検証目的の 99.3% は ILD が作っている（実質 ILD 単独最適化） | §10.2 |
| F3 | カタログ天井 11.4% (30k) — 上限は選択以前に決まる | §10.3, §9.1 |
| F4 | **α のスケール病理**: 候補内 r の std 0.02–0.05 → α が実質効かない。z 標準化で回復 | §11.1 |
| F5 | 共起検索（学習なし）が SVD 候補に勝つ: 0.1221 → 0.1695, +0.0474 | §11.2, §12 |
| F6 | その差は関連度重み付き再生では消える（α=0 では hit 差 0）→ 効果は候補生成側 | §12.2 |
| F7 | **元スケールでは ε-制約が選択不能**（feasible が relevance のみ）。z カーネルで 4 変種 | §13.3 |
| F8 | 旧目的が選んだ fixed_0 は 15 変種中最下位。z_fixed_1 が MRR 同等で ILD +0.068 | §13.4–13.5 |
| F9 | recency decay τ=2 で recall@100 0.0911 → 0.1215 (p=0.046) | §10.4–10.5 |
| F10 | MRR の相対 MDE は Hit の約 1/2（0.626 vs 1.326）→ MRR の方が鋭い測定器 | §13.6 |

## 14.2 推薦システムへの貢献

1. **多様性の評価設計という問題設定**を立て、その 3 つの罠（検定力・目的内訳・スケール）を実測で示した。
2. **α は「強さ」ではなく「スケールを持つパラメータ」**であり、前処理（候補内 z 標準化）を設計しないと意味を持たない。実務でハイパーパラメータ探索が効かない原因の一つ。
3. **MRR = reach × MRR_cond の分解**は、改善すべき段（候補生成か選択か）を切り分ける診断道具になる。
4. **ε-制約という目的設計**（関連度を (1-ε) 以内に保ちつつ ILD を最大化）で、旧来の重み付き和より解釈可能な運用点が得られる。
5. **学習不要の共起候補検索**が SVD 候補を上回る。CPU 2 コアでも回る現実的な改善手段。

## 14.3 できなかった点（限界）

`docs/LIMITATIONS.md` §A の L1–L10。特に:
- L1 二塔検索の再学習が未完（既存 epoch=2 の結果を再利用）
- L2 主実験 1,500 人では MRR でも差が出ない（full eligible で初めて p=0.020）
- L3 改善が別々の評価時点で示されている（統合パイプライン未検証）
- L10 時分割は 1 通り（T1/T2 絶対時刻）

## 14.4 今後取り組むべき追加実験（優先順）

1. **統合パイプライン** — 共起候補 ∪ SVD + z スケール DPP + ε-制約を 1 本に。合格ライン: MRR が relevance 以上、ILD +0.05 以上、p<0.05
2. **カタログ拡大** — 100k で SVD 再学習。合格ライン: recall@100 > 0.169
3. **二塔の再学習** — ベクトル化 `build_events_fast` で 10–30 ep。合格ライン: recall@100 > 0.169
4. **共起カーネル** — kernel の S を共起類似度に。合格ライン: ILD 低下かつ MRR 同等以上
5. **複数シード** — SEED ∈ {42,43,44}。合格ライン: 3/3 で z_fixed_1 が選ばれる
6–9. ε 感度 / 分割頑健性 / 正規化の代替 / 検定力のモンテカルロ確認

## 14.5 このノートブックの再現

```bash
python3 harness/base_run.py                 # 初回のみ
python3 harness/smoke/smoke_section13.py    # §13 を再実行
python3 harness/cli.py list                 # 何があるか
```
続きをやる人は `docs/AGENT_GUIDE.md` を最初に読むこと。
"""),
    code("""
# §14.1 総括の数値を 1 か所から確認する（キャッシュ走査のみ・再計算なし）
from pathlib import Path
import json

def _load(name, base=None):
    for base in (base or []):
        p = Path(base) / name
        if p.exists():
            return json.loads(p.read_text())
    return None

print("── 主要な発見の数値（docs/FINDINGS.md と一致すること） ──")
_v = _load("exp_mrr_val.json", [])
if _v:
    print("§13 検証 選択:", _v.get("pick", "n/a"))
_t = _load("exp_mrr_test.json", [])
if _t:
    tf = _t.get("test_full", {})
    print("§13 テスト full mrr:", tf.get("mrr", "n/a"))
_p = _load("diag_power.json", [])
if _p:
    print("§10.1 検定力:", _p.get("power", "n/a"))
_a = _load("exp_alpha.json", [])
if _a:
    print("§11.1 α スケール病理:", list(_a)[:3])
print("※ 数値の正本は docs/FINDINGS.md。ここは存在確認用。")
""")
]


def main() -> int:
    nb = json.loads(NB.read_text())
    cells = nb["cells"]
    src_all = "".join("".join(c["source"]) for c in cells)

    if MARK not in src_all:
        # タイトルセルの直後（cell 1 の後）に挿入
        ins = 2
        cells[ins:ins] = SEC0
        print(f"§0 を {len(SEC0)} セル挿入（index {ins}）")
    else:
        print("§0 は既にあるのでスキップ")

    if MARK14 not in "".join("".join(c["source"]) for c in cells):
        cells.extend(SEC14)
        print(f"§14 を {len(SEC14)} セル追加")
    else:
        print("§14 は既にあるのでスキップ")

    nb["cells"] = cells
    NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print(f"total cells: {len(cells)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
