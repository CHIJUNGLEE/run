#!/usr/bin/env python3
"""harness の入口。list / show / smoke の 3 コマンドだけ。

    python3 harness/cli.py list                # 何があるか
    python3 harness/cli.py show exp_mrr_test   # キャッシュ JSON の中身（要約）
    python3 harness/cli.py smoke 10            # §10 の smoke を実行
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.core.paths import CACHE, DOCS, HARNESS, NOTEBOOK, ROOT  # noqa: E402


def _cmd_list() -> int:
    print(f"repo      : {ROOT}")
    print(f"notebook  : {NOTEBOOK.name} ({NOTEBOOK.stat().st_size // 1024} KB)")
    for sub, pat in (("experiments", "*.py"), ("builders", "*.py"), ("smoke", "*.py")):
        files = sorted((HARNESS / sub).glob(pat))
        print(f"\n[{sub}] ({len(files)})")
        for f in files:
            print(f"  {f.name}")
    print(f"\n[cache] ({CACHE})")
    for f in sorted(CACHE.glob("*")):
        print(f"  {f.name:28s} {f.stat().st_size / 1e6:8.2f} MB")
    print(f"\n[docs] ({DOCS})")
    for f in sorted(DOCS.glob("*")):
        print(f"  {f.name}")
    return 0


def _cmd_show(name: str) -> int:
    path = Path(name)
    if not path.exists():
        path = CACHE / (name if name.endswith(".json") else name + ".json")
    if not path.exists():
        print(f"見つかりません: {name}", file=sys.stderr)
        return 1
    obj = json.loads(path.read_text())

    def walk(x, prefix=""):
        if isinstance(x, dict):
            for k, v in x.items():
                if isinstance(v, (dict, list)):
                    print(f"{prefix}{k}: <{type(v).__name__} len={len(v)}>")
                    walk(v, prefix + "  ")
                else:
                    print(f"{prefix}{k}: {v!r}")
        elif isinstance(x, list):
            for i, v in enumerate(x[:5]):
                print(f"{prefix}[{i}]: {v!r}")
            if len(x) > 5:
                print(f"{prefix}... ({len(x)} items)")
        else:
            print(f"{prefix}{x!r}")

    print(f"# {path}")
    walk(obj)
    return 0


def _cmd_smoke(n: str) -> int:
    script = HARNESS / "smoke" / f"smoke_section{n}.py"
    if not script.exists():
        cands = sorted((HARNESS / "smoke").glob("smoke_section*.py"))
        print(f"{script.name} はありません。候補: {[c.name for c in cands]}")
        return 1
    print(f"→ {script}")
    return subprocess.call([sys.executable, str(script)], cwd=str(ROOT))


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    cmd, rest = argv[1], argv[2:]
    if cmd == "list":
        return _cmd_list()
    if cmd == "show":
        return _cmd_show(rest[0]) if rest else (print("show <name>"), 1)[1]
    if cmd == "smoke":
        return _cmd_smoke(rest[0]) if rest else (print("smoke <N>"), 1)[1]
    print(f"unknown command: {cmd}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
