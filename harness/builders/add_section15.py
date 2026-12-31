#!/usr/bin/env python3
"""ノートブック末尾に §15（論文用の図表 — RQ ↔ 図 ↔ 表）を追加する。

    python3 harness/builders/add_section15.py

冪等: すでに §15 があれば何もしない。
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.core.paths import NOTEBOOK as NB  # noqa: E402

MARK = "§15 論文用の図表"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    src = text.strip("\n")
    ast.parse(src)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(True),
    }


SEC15 = [
    md("""
# §15 論文用の図表 — RQ ↔ 図 ↔ 表

この節は **「主張 1 つ＝図 1 枚」** を満たす最終図表を 1 か所に集める。
設計書（対応表・使い道の全パターン・選定理由）は `docs/FIGURES.md`。

## 15.1 3 つの RQ と、それぞれを 1 枚で見せる図

| RQ | 主張（査読者に伝える 1 文） | 主図 | 支える図 | 表 |
|---|---|---|---|---|
| **RQ1** 多様性は関連度をどれだけ犠牲にするか | 旧目的 `fixed_0` は MRR を有意に下げ（p=0.012）、新目的 `z_fixed_1` は下げずに ILD +0.068 | 図15.6 | 図15.5 | 表4–6 |
| **RQ2** その犠牲の測定は何に阻まれているか | Hit@2 の検定力 20.4% / 目的の 99.3% は ILD / 天井 11.4% → 測れていない | 図15.2 | 図15.3 | 表1, 表9 |
| **RQ3** 目的の再設計で解けるか | α は候補内 std 0.0117 で効いていない → z 標準化で回復。ε-制約は元スケールで選択不能、z で 4 変種。MRR は検定力 2 倍 | 図15.4・15.5・15.7 | — | 表2, 表3, 表7 |
| （導入） | 4 つの転回と、それぞれの数値を 1 枚で | 図15.1 | — | 表1 |
| （第1段） | reach は選択を触らず上げられる（0.1221 → 0.1695 → 0.2096） | 図15.8 | — | 表8 |

## 15.2 図の並び = 論文の流れ

```
図15.1 全体像
  → 15.2 / 15.3  (RQ2) 測れていない 3 つの壁
      → 15.4     (RQ3) 失敗の正体は α のスケール
          → 15.5 (RQ3) 元スケールでは選べない → z で初めて選べる
              → 15.6 (RQ1) 選んだ答え：精度は落ちない・多様性は上がる   ← 主図
                  → 15.7 (RQ3) そう判断してよいのは検定力が 2 倍あるから
                      → 15.8 前提：第 1 段の reach を先に上げる
```

## 15.3 使い道のパターン（16 案の棚卸し → 採否）

| # | 用途 | 採否 |
|---|---|---|
| U1 | 1 章・要旨の 1 図 | 採用（図15.1） |
| U2 | 4 章 RQ2 | 採用（図15.2, 15.3） |
| U3 | 5 章 α のスケール病理（F4） | 採用（図15.4） |
| U4 | 5 章 ε-制約の選択不能（F7） | 採用（図15.5） |
| U5 | 6 章 主結果（RQ1） | 採用・**主図**（図15.6） |
| U6 | 3 章 主指標の正当化（F10） | 採用（図15.7） |
| U7 | 5 章 候補生成の改善（F5/F9） | 採用（図15.8） |
| U8 | 口頭発表 15 分・スライド 3 枚 | 採用（15.1 → 15.6 → 15.7 の 3 枚に絞る） |
| U9 | ポスター 1 枚（15.1 を 4 分割） | 不採用（読めなくなる） |
| U10 | 「検定力は足りているのか」への回答 | 採用（図15.2(a)） |
| U11 | 「Multi-seed は？」への回答 | 表1 の n=424 行で答える（図にしない） |
| U12 | 「データが小さいのでは」への回答 | 採用（図15.3） |
| U13 | 実務者への注意喚起（α を上げても効かない） | 採用（図15.4(b)） |
| U14 | 付録: 全 15 変種の表 | 採用（表3） |
| U15 | 付録: ブートストラップ生値 | 採用（表5） |
| U16 | 付録: 目的関数の内訳（F2） | 採用（図15.2(b)） |

試作して捨てた図（15 変種一括の散布図 / 費用対効果の比 / reach×MRR_cond の積み上げ棒 /
順位ヒストグラム / log q のボックスプロット / 3D 目的曲面 / 学習曲線）と、その理由は
`docs/FIGURES.md` §2.2 にある。

## 15.4 図の正規実装と不変条件

- 生成: `harness/figures/make_figures.py`（唯一の正規実装、`--list` で一覧）
- 入力: `harness/cache/fig_data.json`（`harness/experiments/exp_figdata.py` が 2.3 秒で作る）
- 出力: `docs/figures/fig15_*.png`（8 枚）と `docs/tables/table*.csv`（9 本）
- 図の中に手書きの数値はない（すべて `fig_data.json` からの f-string）。
  食い違ったら `docs/FINDINGS.md` が正本で、`exp_figdata.py` を直す。
- 数値の再計算は α 掃引のみ（`harness/experiments/exp_alpha_sweep.py`）。他は既存 JSON の集約で、
  test は 1 回だけのまま。
"""),
    code("""
# §15 図表を再生成して一覧を出す（fig_data.json が無ければ作り方を案内して止まる）
from pathlib import Path
import sys, json, subprocess

_root = Path.cwd()
if not (_root / "harness").exists():
    for cand in Path.cwd().parents:
        if (cand / "harness").exists():
            _root = cand
            break
sys.path.insert(0, str(_root))

_figdata = _root / "harness" / "cache" / "fig_data.json"
print("fig_data.json:", "あり" if _figdata.exists() else "なし")
if not _figdata.exists():
    print("先に python3 harness/experiments/exp_figdata.py を実行してください。")
else:
    _D = json.loads(_figdata.read_text())
    print("blocks:", ", ".join(_D.keys()))
    r = subprocess.run(
        [sys.executable, str(_root / "harness" / "figures" / "make_figures.py")],
        cwd=str(_root), capture_output=True, text=True)
    print(r.stdout[-2000:])
    if r.returncode:
        print(r.stderr[-2000:])

for _p in sorted((_root / "docs" / "figures").glob("fig15_*.png")):
    print("  ", _p.relative_to(_root), f"{_p.stat().st_size / 1024:.0f} KB")
for _p in sorted((_root / "docs" / "tables").glob("table*.csv")):
    print("  ", _p.relative_to(_root), f"{_p.stat().st_size / 1024:.1f} KB")
"""),
]


def main() -> int:
    nb = json.loads(NB.read_text())
    cells = nb["cells"]
    src_all = "".join("".join(c["source"]) for c in cells)
    if MARK in src_all:
        print("§15 は既にあるのでスキップ")
    else:
        cells.extend(SEC15)
        print(f"§15 を {len(SEC15)} セル追加")
    nb["cells"] = cells
    NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print(f"total cells: {len(cells)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
