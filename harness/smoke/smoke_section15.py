"""Smoke-test §15（論文用の図表）: fig_data.json から図を再生成して成果物を確認する。

    python3 harness/smoke/smoke_section15.py

図表は base.pkl を必要としない（fig_data.json があれば 6 秒で終わる）。
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.core.paths import CACHE, DOCS, HARNESS, ROOT  # noqa: E402

t0 = time.time()


def log(*a):
    print(f'[{time.time() - t0:6.1f}s]', *a, flush=True)


def main() -> int:
    data = CACHE / 'fig_data.json'
    if not data.exists():
        log('fig_data.json がありません → exp_figdata.py を実行')
        r = subprocess.run([sys.executable, str(HARNESS / 'experiments' / 'exp_figdata.py')],
                           cwd=str(ROOT), capture_output=True, text=True)
        log(r.stdout[-800:], r.stderr[-800:])
        assert data.exists(), 'fig_data.json を作れなかった'

    D = json.loads(data.read_text())
    need = {'power', 'ild_share', 'alpha_scale', 'frontier', 'test_table',
            'mde', 'recall', 'ceiling', 'funnel'}
    missing = need - set(D)
    assert not missing, f'fig_data.json に無いブロック: {missing}'
    log('fig_data blocks OK:', len(D))

    r = subprocess.run([sys.executable, str(HARNESS / 'figures' / 'make_figures.py')],
                       cwd=str(ROOT), capture_output=True, text=True)
    log(r.stdout[-1500:])
    assert r.returncode == 0, r.stderr[-1500:]

    figs = sorted((DOCS / 'figures').glob('fig15_*.png'))
    tabs = sorted((DOCS / 'tables').glob('table*.csv'))
    log('figures:', len(figs), 'tables:', len(tabs))
    assert len(figs) == 8, f'図は 8 枚のはず（{len(figs)}）'
    assert len(tabs) == 9, f'表は 9 本のはず（{len(tabs)}）'
    for p in figs:
        assert p.stat().st_size > 20_000, f'{p.name} が小さすぎる'

    # 数値の整合（docs/FINDINGS.md の正本と突き合わせ）
    assert abs(D['power']['power_at_ncand'] - 0.204) < 5e-3, D['power']['power_at_ncand']
    assert D['power']['n_required'] == 424
    assert abs(D['ild_share']['mean'] - 0.9931) < 5e-3
    assert D['frontier_meta']['feasible_orig'] == ['relevance']
    assert len(D['frontier_meta']['feasible_z']) == 4
    assert 'fixed_1' in D['frontier_meta']['feasible_z']          # z スケール側の呼び名
    assert 'fixed_0' not in D['frontier_meta']['feasible_z']       # 旧目的の選択は選べない
    assert D['frontier_meta']['pick_old'] == 'fixed_0'
    assert D['frontier_meta']['pick_new'] == 'z_fixed_1'
    log('numbers match FINDINGS.md')

    log('SECTION 15 SMOKE TEST PASSED')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
