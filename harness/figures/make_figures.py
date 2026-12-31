#!/usr/bin/env python3
"""論文用の図表を 1 か所で作る（唯一の正規実装）。

入力 : harness/cache/fig_data.json  （`harness/experiments/exp_figdata.py` が作る）
出力 : docs/figures/fig15_*.png, docs/tables/table*.csv

設計方針
--------
* 図は「主張 1 つ = 図 1 枚」。どの図も RQ に対応づけてある（docs/FIGURES.md）。
* 数値は fig_data.json だけを読む（再計算しない・再学習しない）。
* フォントは Noto Sans CJK JP（無ければ DejaVu にフォールバック）。

    python3 harness/figures/make_figures.py            # 全図＋全表
    python3 harness/figures/make_figures.py --list     # 図の一覧
    python3 harness/figures/make_figures.py 15.6       # 1 枚だけ
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.core.paths import CACHE, DOCS  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mp  # noqa: E402

FIG_DIR = DOCS / 'figures'
TAB_DIR = DOCS / 'tables'
DATA = CACHE / 'fig_data.json'

# 論文で使い回す色（relevance=青灰, 旧目的=錆色, 新目的=緑, 動的=黄土）
C_REL, C_OLD, C_NEW, C_DYN, C_GRY = '#4d5970', '#a86343', '#2e7d32', '#a07c40', '#8b8b8b'

plt.rcParams.update({
    'font.family': ['Noto Sans CJK JP', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'figure.dpi': 110,
    'savefig.dpi': 150,
    'axes.titlesize': 10.5,
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.5,
})


def load_data(path: Path | str | None = None) -> dict:
    p = Path(path) if path else DATA
    if not p.exists():
        raise FileNotFoundError(
            f'{p} がありません。先に `python3 harness/experiments/exp_figdata.py` を実行してください。')
    return json.loads(Path(p).read_text())


def _save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f'{name}.png'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    return out


# ─────────────────────────── 図15.1 ストーリー（4 つの転回） ───────────────────────────
def fig15_1(D):
    """1 枚で論文の主張が追える地図。上段=転回, 下段=その数値。"""
    fig, ax = plt.subplots(figsize=(13.2, 5.0))
    ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis('off')

    def box(x, y, w, h, head, body, fc, ec='#1c2734', lw=1.4):
        ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.7',
                                       fc=fc, ec=ec, lw=lw))
        ax.text(x + w / 2, y + h - 2.2, head, ha='center', va='top',
                fontsize=10, fontweight='bold')
        ax.text(x + w / 2, y + h - 7.2, body, ha='center', va='top', fontsize=8.8)

    def arrow(x1, x2, y=30):
        ax.annotate('', xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle='-|>', color='#55617a', lw=1.8))

    ws, gap = 21, 4.5
    xs = [1.5 + i * (ws + gap) for i in range(4)]
    p, a, m = D['power'], D['ild_share'], D['frontier_meta']
    hdr = [
        ('① 天井', '正解になり得る上限は\nカタログが決める',
         f"天井 {D['ceiling']['test'][0] * 100:.1f}%（30k 冊）\n候補 100 冊に残るのは\n"
         f"{D['funnel']['n'][2]}/{D['funnel']['n'][0]} = {D['funnel']['n'][2] / D['funnel']['n'][0] * 100:.2f}%"),
        ('② 測定器', 'Hit@2 は\n何も測っていない',
         f"検定力 {p['power_at_ncand'] * 100:.1f}%\n目的の {a['mean'] * 100:.1f}% が ILD\n"
         f"正解は中央 {D['med_rank']['relevance']:.0f} 位"),
        ('③ スケール', 'α は効いていない\n（失敗の正体）',
         f"候補内 r の std {D['scale_diag']['r_std_median']:.4f}\n"
         f"α=8 でも関連度 0.23→{D['alpha_scale']['orig'][-1]:.2f}\n"
         f"z 標準化で 0.23→{D['alpha_scale']['zscore'][1]:.2f}"),
        ('④ 目的地', 'MRR で選び直す',
         f"旧目的 = fixed_0\nMRR_cond 0.051（最下位）\n"
         f"新目的 = z_fixed_1\nMRR 同等・ILD +0.068"),
    ]
    fcs = ['#ecead8', '#f3ede1', '#e6efe5', '#dce8e6']
    for i, (h, b, n) in enumerate(hdr):
        box(xs[i], 16, ws, 22, h, b, fcs[i], lw=1.8 if i == 3 else 1.2)
        ax.text(xs[i] + ws / 2, 12.2, n, ha='center', va='top', fontsize=8.4,
                color='#2c3547',
                bbox=dict(boxstyle='round,pad=0.45', fc='white', ec='#c8cfda', lw=.8))
    for i in range(3):
        arrow(xs[i] + ws - 0.4, xs[i + 1] + 0.4, y=27)

    ax.text(50, 5.0,
            '結論: 多様性の「トレードオフ」に見えていたものの大半は、測り方（検定力・目的の内訳・α のスケール）に由来する。'
            '主指標を MRR に置き直し、α を候補内 z 標準化すると、'
            '精度を統計的に落とさず ILD を 0.179 → 0.247 に上げる運用点が初めて選べる。',
            ha='center', va='center', fontsize=9.4, color='#1f2933',
            bbox=dict(boxstyle='round,pad=0.6', fc='#fff8e1', ec='#e0c070'))
    ax.set_title('図15.1 論文のストーリー：4 つの転回と、それぞれの数値', fontsize=12)
    return _save(fig, 'fig15_1_story')


# ─────────────────────────── 図15.2 測定器の粗さ（RQ2） ───────────────────────────
def fig15_2(D):
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.2))
    p = D['power']

    ax = axes[0]
    ax.plot(p['ns'], p['power'], color=C_REL, lw=1.9)
    ax.axhline(.8, ls='--', lw=1, color=C_GRY)
    ax.axvline(p['n_cand'], ls=':', color=C_OLD)
    ax.axvline(p['n_required'], ls=':', color=C_NEW)
    ax.plot([p['n_cand']], [p['power_at_ncand']], 'o', ms=8, color=C_OLD, zorder=4)
    ax.annotate(f"現状 n={p['n_cand']} → 検定力 {p['power_at_ncand']:.2f}",
                xy=(p['n_cand'], p['power_at_ncand']), xytext=(55, 0.30),
                arrowprops=dict(arrowstyle='->', lw=.8), fontsize=8.8)
    ax.annotate(f"80% には n={p['n_required']}", xy=(p['n_required'], .8),
                xytext=(120, 0.55), arrowprops=dict(arrowstyle='->', lw=.8), fontsize=8.8)
    ax.set_xlabel('候補内に正解がある件数 n'); ax.set_ylabel('検定力（的中の2倍の差を検出）')
    ax.set_title('(a) Hit@2 の検定力は 20%'); ax.set_ylim(0, 1.02); ax.grid(alpha=.3)

    ax = axes[1]
    s = D['ild_share']
    y = np.arange(len(s['policy']))
    ax.barh(y, s['share'], color=[C_OLD if v >= .99 else '#c9a227' for v in s['share']])
    ax.set_yticks(y); ax.set_yticklabels(s['policy'], fontsize=7.6)
    ax.invert_yaxis(); ax.set_xlim(0, 1.16)
    for i, v in enumerate(s['share']):
        ax.text(min(v, 1.0) + .01, i, f'{v:.3f}', va='center', fontsize=7.2)
    ax.axvline(s['mean'], ls='--', color='#333', lw=1)
    ax.set_xlabel('検証目的に占める ILD 項の割合')
    ax.set_title(f"(b) 目的の {s['mean'] * 100:.1f}% は ILD（実質 ILD 単独）")
    ax.grid(alpha=.25, axis='x')

    ax = axes[2]
    for pol, col, ls in (('relevance', C_REL, '-'), ('fixed_0', C_OLD, '-'),
                         ('z_fixed_1', C_NEW, '-')):
        r = np.sort(np.array(D['rank_ecdf'][pol]))
        ax.step(r, np.arange(1, len(r) + 1) / len(r), where='post', color=col, lw=1.8, ls=ls,
                label=f'{pol}（中央 {D["med_rank"][pol]:.1f} 位）')
    ax.axvline(2, color='#333', ls='--', lw=1)
    ax.annotate('Hit@2 が見る範囲（2 位以内）', xy=(2, .78), xytext=(2.8, .62),
                fontsize=8.6, arrowprops=dict(arrowstyle='->', lw=.8))
    ax.set_xscale('log'); ax.set_xlabel('候補内での正解の順位'); ax.set_ylabel('累積割合')
    ax.set_title(f"(c) 正解は {D['med_rank']['relevance']:.0f}〜{D['med_rank']['fixed_0']:.0f} 位にいる")
    ax.legend(fontsize=7.8, loc='lower right'); ax.grid(alpha=.3)
    fig.suptitle('図15.2 測定器の粗さ：Hit@2 は「2 位以内」というごく裾だけを見ている（RQ2）',
                 fontsize=11.5)
    fig.tight_layout()
    return _save(fig, 'fig15_2_instrument')


# ─────────────────────────── 図15.3 天井とファネル（RQ2） ───────────────────────────
def fig15_3(D):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    ax = axes[0]
    c = D['ceiling']
    ax.plot(c['cap'], c['train'], 'o-', color=C_REL, lw=1.8, label='学習行の被覆率')
    ax.plot(c['cap'], c['test'], 's-', color=C_OLD, lw=1.8,
            label='テスト高評価の被覆率（= 天井）')
    ax.set_xscale('log')
    for cap, v in zip(c['cap'], c['test']):
        ax.annotate(f'{v:.3f}', xy=(cap, v), xytext=(0, 7), textcoords='offset points',
                    ha='center', fontsize=8)
    ax.axvline(30000, ls=':', color=C_GRY)
    ax.annotate('本実験 30,000 冊', xy=(30000, .55), xytext=(4, 0), textcoords='offset points',
                fontsize=8.4, color='#333', rotation=90)
    ax.set_xlabel('CATALOG_MAX（学習カタログの冊数）'); ax.set_ylabel('被覆率')
    ax.set_title('(a) 正解になり得る上限はカタログが決める')
    ax.legend(fontsize=8, loc='upper left'); ax.grid(alpha=.3)

    ax = axes[1]
    f = D['funnel']
    lbl = ['① 高評価\nレビュー', '② 学習\nカタログ内', '③ 候補\n100 冊内', '④ 最終 2 冊\nに的中']
    bars = ax.bar(range(4), f['n'], color=[C_REL, '#4d7f7c', C_DYN, C_OLD])
    ax.set_yscale('log')
    for i, n in enumerate(f['n']):
        ax.text(i, n * 1.35, f'{n:,}\n({n / f["n"][0] * 100:.2f}%)', ha='center', fontsize=8.4)
    ax.set_xticks(range(4)); ax.set_xticklabels(lbl, fontsize=8.4)
    ax.set_ylim(.5, 3e4); ax.set_ylabel('件数（対数）')
    ax.set_title('(b) 正解はどこで落ちるか（テスト 1,500 人）')
    ax.grid(alpha=.3, axis='y')
    fig.suptitle('図15.3 天井とファネル：選択の前で 99.97% が落ちている（RQ2）', fontsize=11.5)
    fig.tight_layout()
    return _save(fig, 'fig15_3_ceiling_funnel')


# ─────────────────────────── 図15.4 α スケール病理（F4 / RQ3） ───────────────────────────
def fig15_4(D):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    a = D['alpha_scale']
    ax = axes[0]
    ax.plot(a['alphas'], a['orig'], 'o-', color=C_OLD, lw=1.9,
            label='元スケール： q = exp(α/2・(r − max r))')
    ax.plot(a['alphas'], a['zscore'], 's-', color=C_NEW, lw=1.9,
            label='候補内 z 標準化： r → (r − μ)/σ')
    ax.axhline(a['orig'][0], ls=':', color=C_GRY, lw=1)
    ax.annotate(f"α=8 でも {a['orig'][-1]:.2f}", xy=(8, a['orig'][-1]), xytext=(4.0, .55),
                color=C_OLD, fontsize=8.8,
                arrowprops=dict(arrowstyle='->', color=C_OLD, lw=.9))
    ax.annotate(f"α=1 で {a['zscore'][1]:.2f}", xy=(1, a['zscore'][1]), xytext=(2.3, .84),
                color=C_NEW, fontsize=8.8,
                arrowprops=dict(arrowstyle='->', color=C_NEW, lw=.9))
    ax.set_xlabel('α（品質項の強さ）'); ax.set_ylabel('スレートの平均関連度')
    ax.set_title('(a) α を上げても関連度が動かない（＝品質項が死んでいる）')
    ax.legend(fontsize=8, loc='lower right'); ax.grid(alpha=.3); ax.set_ylim(.18, 1.0)

    ax = axes[1]
    sd = D['scale_diag']['logq_std']
    x = np.arange(2); w = .34
    orig = [sd['1']['orig'], sd['8']['orig']]
    zs = [sd['1']['zscore'], sd['8']['zscore']]
    ax.bar(x - w / 2, orig, w, color=C_OLD, label='元スケール')
    ax.bar(x + w / 2, zs, w, color=C_NEW, label='z 標準化')
    ax.set_yscale('log')
    for i, (v1, v2) in enumerate(zip(orig, zs)):
        ax.text(i - w / 2, v1 * 1.3, f'{v1:.4f}', ha='center', fontsize=8)
        ax.text(i + w / 2, v2 * 1.3, f'{v2:.3f}', ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(['α=1', 'α=8'])
    ax.set_ylabel('log q の標準偏差（対数軸）')
    ax.set_title(f"(b) 候補内 r の std は {D['scale_diag']['r_std_median']:.4f}（振れ幅が足りない）")
    ax.legend(fontsize=8); ax.grid(alpha=.3, axis='y')
    fig.suptitle('図15.4 α のスケール病理：α は効いておらず、前処理の設計で初めて効く（新発見 F4）',
                 fontsize=11.5)
    fig.tight_layout()
    return _save(fig, 'fig15_4_alpha_scale')


# ─────────────────────────── 図15.5 検証フロンティアと ε-制約（RQ1・RQ3） ───────────────────────────
def fig15_5(D):
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    m, fs = D['frontier_meta'], D['frontier']
    orig = [f for f in fs if f['scale'] == 'orig']
    zed = [f for f in fs if f['scale'] == 'z' and f['policy'] not in ('relevance', 'fixed_0')]

    ax.scatter([f['ild'] for f in orig], [f['mrr_cond'] for f in orig], marker='o', s=64,
               color=C_OLD, alpha=.9, label='元スケール（旧目的の探索空間）', zorder=3)
    ax.scatter([f['ild'] for f in zed], [f['mrr_cond'] for f in zed], marker='s', s=58,
               color=C_NEW, alpha=.9, label='候補内 z 標準化（新しい探索空間）', zorder=3)

    th = m['thresh']
    ax.axhline(th, ls='--', color='#333', lw=1.2, zorder=2)
    ax.axhspan(th, 0.092, color=C_NEW, alpha=.07, zorder=1)
    ax.text(0.325, th + 0.0010, f'ε-制約の境界  MRR_cond ≥ {th:.4f}（relevance の 99%）',
            fontsize=9, color='#222')
    ax.text(0.325, th + 0.0026, '境界の上（緑の帯）に入る点だけが「選べる」',
            fontsize=8.6, color=C_NEW)

    by = {(f['scale'], f['policy']): f for f in fs}
    rel, old, new = by[('orig', 'relevance')], by[('orig', 'fixed_0')], by[('z', 'fixed_1')]
    ax.annotate('relevance（参照点・ILD 最小）', xy=(rel['ild'], rel['mrr_cond']),
                xytext=(0.195, 0.0880), fontsize=9, color=C_REL,
                arrowprops=dict(arrowstyle='->', color=C_REL, lw=1.0))
    ax.annotate('旧目的が選んだ点 fixed_0\n（MRR_cond は 15 変種中 最下位）',
                xy=(old['ild'], old['mrr_cond']), xytext=(0.330, 0.0500), fontsize=9, color=C_OLD,
                arrowprops=dict(arrowstyle='->', color=C_OLD, lw=1.2))
    ax.annotate('新目的が選んだ点 z_fixed_1\n（MRR 同等・ILD 0.18 → 0.24）',
                xy=(new['ild'], new['mrr_cond']), xytext=(0.245, 0.0680), fontsize=9, color=C_NEW,
                arrowprops=dict(arrowstyle='->', color=C_NEW, lw=1.2))

    # feasible 点に印
    for f in zed + orig:
        if f['mrr_cond'] >= th:
            ax.plot(f['ild'], f['mrr_cond'], 'o', ms=14, mfc='none', mec='#333', mew=1.0, ls='none', zorder=4)

    ax.set_xlabel('ILD（多様性：大きいほど多様）'); ax.set_ylabel('MRR_cond（順位の質：大きいほど正確）')
    ax.set_title('図15.5 検証フロンティアと ε-制約：元スケールでは「選べる点」が 1 つしかない')
    ax.set_xlim(0.155, 0.60); ax.set_ylim(0.044, 0.092)
    ax.legend(fontsize=8.2, loc='lower left', framealpha=.95)
    ax.grid(alpha=.3)
    fig.tight_layout()
    return _save(fig, 'fig15_5_frontier')


# ─────────────────────────── 図15.6 テスト結果とブートストラップ（RQ1 の答え） ───────────────────────────
def fig15_6(D):
    tt, boot = D['test_table'], D['boot']
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.8))

    ax = axes[0]
    colmap = {'relevance': C_REL, 'fixed_0': C_OLD, 'dynamic_0_2': C_DYN,
              'z_fixed_1': C_NEW, 'z_fixed_2': '#7cb342'}
    off = {'relevance': (8, 4), 'z_fixed_2': (8, 8), 'z_fixed_1': (8, -4),
           'dynamic_0_2': (8, -2), 'fixed_0': (8, -3)}
    for i, pol in enumerate(tt['policy']):
        ax.scatter(tt['ild'][i], tt['mrr'][i], s=90, color=colmap[pol], zorder=3)
        ax.annotate(pol, (tt['ild'][i], tt['mrr'][i]), textcoords='offset points',
                    xytext=off[pol], fontsize=9, color=colmap[pol])
    ax.annotate('', xy=(tt['ild'][3], tt['mrr'][3]), xytext=(tt['ild'][0], tt['mrr'][0]),
                arrowprops=dict(arrowstyle='->', color=C_NEW, lw=1.3, alpha=.7))
    ax.text(0.235, 0.00126, 'ほぼ同じ精度のまま\n右へ（多様性↑）', fontsize=8.4, color=C_NEW)
    ax.set_xlabel('ILD（多様性）'); ax.set_ylabel('MRR')
    ax.set_title('(a) テスト（full eligible：4,346 人 / 9,815 正解時点）')
    ax.grid(alpha=.3); ax.set_ylim(0.00062, 0.00155)

    ax = axes[1]
    names = {('relevance', 'fixed_0'): 'relevance → fixed_0\n（旧目的の選択）',
             ('fixed_0', 'z_fixed_1'): 'fixed_0 → z_fixed_1\n（新目的の選択）',
             ('relevance', 'z_fixed_1'): 'relevance → z_fixed_1',
             ('relevance', 'dynamic_0_2'): 'relevance → dynamic_0_2'}
    order = [('relevance', 'fixed_0'), ('relevance', 'dynamic_0_2'),
             ('relevance', 'z_fixed_1'), ('fixed_0', 'z_fixed_1')]
    rows = {(b['a_pol'], b['b_pol']): b for b in boot
            if b['setting'] == 'test_full' and b['metric'] == 'rr'}
    y = np.arange(len(order))[::-1]
    for yy, k in zip(y, order):
        r = rows[k]
        col = C_NEW if k == ('fixed_0', 'z_fixed_1') else (C_GRY if k == ('relevance', 'z_fixed_1') else C_OLD)
        ax.errorbar(r['diff'], yy, xerr=[[r['diff'] - r['lo']], [r['hi'] - r['diff']]],
                    fmt='none', ecolor='#444', elinewidth=1.2, capsize=4)
        ax.scatter(r['diff'], yy, s=70, color=col, zorder=3)
        star = '有意' if r['p'] < 0.05 else 'n.s.'
        ax.text(r['hi'] + 0.00005, yy, f"p={r['p']:.3f} ({star})", va='center', fontsize=8.4)
    ax.axvline(0, color='#333', lw=1)
    ax.set_yticks(y); ax.set_yticklabels([names[k] for k in order], fontsize=8.4)
    ax.set_xlabel('MRR の差（利用者クラスタ・ブートストラップ，95% CI，B=1000）')
    ax.set_title('(b) 旧目的の選択は有意に悪い／新目的は悪くない')
    ax.set_xlim(-0.0017, 0.0019)
    ax.grid(alpha=.3, axis='x')
    fig.suptitle('図15.6 テストの答え：新目的 z_fixed_1 は精度を落とさず多様性を上げる（RQ1）',
                 fontsize=11.5)
    fig.tight_layout()
    return _save(fig, 'fig15_6_test_answer')


# ─────────────────────────── 図15.7 検定力の比較（MDE, RQ3） ───────────────────────────
def fig15_7(D):
    md = D['mde']
    keys = ['relevance->fixed_0', 'fixed_0->z_fixed_1']
    lbl = ['relevance → fixed_0\n（旧目的の選択）', 'fixed_0 → z_fixed_1\n（新目的の選択）']
    rr = [md[k]['rr']['rel_mde'] for k in keys]
    ht = [md[k]['hit']['rel_mde'] for k in keys]
    ratio = [h / r for r, h in zip(rr, ht)]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0),
                             gridspec_kw={'width_ratios': [1.35, 1]})
    ax = axes[0]
    x = np.arange(2); w = .34
    ax.bar(x - w / 2, rr, w, color=C_NEW, label='MRR')
    ax.bar(x + w / 2, ht, w, color=C_OLD, label='Hit@2')
    for i, (a, b) in enumerate(zip(rr, ht)):
        ax.text(i - w / 2, a + .04, f'{a:.2f}', ha='center', fontsize=9)
        ax.text(i + w / 2, b + .04, f'{b:.2f}', ha='center', fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(lbl, fontsize=8.8)
    ax.set_ylabel('相対最小効果量（80% 検定力）'); ax.set_ylim(0, 2.75)
    ax.set_title('(a) 同じ検定力に必要な差：MRR は小さい差で足りる')
    ax.legend(fontsize=8.5); ax.grid(alpha=.3, axis='y')

    ax = axes[1]
    ax.barh(x, ratio, color=[C_GRY, C_NEW])
    for i, v in enumerate(ratio):
        ax.text(v + .03, i, f'×{v:.1f}', va='center', fontsize=9)
    ax.set_yticks(x); ax.set_yticklabels(['旧目的の選択', '新目的の選択'], fontsize=8.8)
    ax.set_xlim(0, 2.6); ax.set_xlabel('Hit@2 の必要効果量 ÷ MRR の必要効果量')
    ax.set_title('(b) MRR の方が約 2 倍鋭い測定器')
    ax.grid(alpha=.3, axis='x')
    fig.suptitle('図15.7 なぜ主指標を MRR にするか：同じデータで検定力が約 2 倍（RQ3）', fontsize=11.5)
    fig.tight_layout()
    return _save(fig, 'fig15_7_mde')


# ─────────────────────────── 図15.8 候補生成（第 1 段） ───────────────────────────
def fig15_8(D):
    rc, dc = D['recall'], D['decay']
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    ax = axes[0]
    ax.plot(rc['C'], rc['svd'], 'o-', color=C_REL, lw=1.8, label='svd（現行：平均ベクトル）')
    ax.plot(rc['C'], rc['cooc'], 's-', color=C_NEW, lw=1.8, label='cooc（学習なし・共起）')
    ax.plot(rc['C'], rc['blend'], '^-', color=C_DYN, lw=1.8, label='blend（和のスコア）')
    ax.plot(rc['C'], rc['union'], 'd-', color=C_OLD, lw=1.9, label='union（和集合）')
    for i, c in enumerate(rc['C']):
        ax.annotate(f"{rc['union'][i]:.3f}", (c, rc['union'][i]), textcoords='offset points',
                    xytext=(0, 8), ha='center', fontsize=7.6, color=C_OLD)
    ax.set_xscale('log'); ax.set_xlabel('C（候補数）'); ax.set_ylabel('recall@C')
    ax.set_title(f"(a) 候補検索（テスト full cohort，n={rc['n_targets']:,}）")
    ax.legend(fontsize=8, loc='upper left'); ax.grid(alpha=.3)

    ax = axes[1]
    ax.plot(dc['C'], dc['baseline'], 'o-', color=C_REL, lw=1.8, label='現行（直近 20 冊の単純平均）')
    ax.plot(dc['C'], dc['decay'], 's-', color=C_NEW, lw=1.8, label='recency decay（τ=2）')
    ax.annotate(f"recall@100 {dc['baseline'][1]:.3f} → {dc['decay'][1]:.3f}",
                xy=(100, dc['decay'][1]), xytext=(30, dc['decay'][1] + .03), fontsize=8.6,
                arrowprops=dict(arrowstyle='->', lw=.8))
    ax.set_xscale('log'); ax.set_xlabel('C（候補数）'); ax.set_ylabel('recall@C')
    ax.set_title('(b) 履歴の重み付け修正（検証で τ を選択 → テスト一度）')
    ax.legend(fontsize=8, loc='upper left'); ax.grid(alpha=.3)
    fig.suptitle('図15.8 第 1 段（候補生成）：reach は選択を触らずに上げられる', fontsize=11.5)
    fig.tight_layout()
    return _save(fig, 'fig15_8_recall')


# ─────────────────────────── 表（CSV） ───────────────────────────
def tables(D) -> list[Path]:
    import csv
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    outs = []

    def wr(name, header, rows):
        p = TAB_DIR / name
        with p.open('w', newline='') as f:
            w = csv.writer(f); w.writerow(header); w.writerows(rows)
        outs.append(p)

    p, a, m = D['power'], D['ild_share'], D['frontier_meta']
    wr('table1_three_walls.csv',
       ['wall', 'quantity', 'value', 'note'],
       [['検定力', 'Hit@2 power (2x の差)', f"{p['power_at_ncand']:.3f}", f"n={p['n_cand']} 候補内正解"],
        ['検定力', '80% に必要な n', p['n_required'], '現状の 10.9 倍'],
        ['目的の内訳', 'ILD 寄与率（平均）', f"{a['mean']:.4f}", f"最小 {a['min']:.4f}"],
        ['天井', 'テスト高評価の被覆（30k 冊）', f"{D['ceiling']['test'][0]:.4f}", 'カタログが上限を決める'],
        ['天井', 'テスト高評価の被覆（100k 冊）', f"{D['ceiling']['test'][2]:.4f}", '拡張時の参考値'],
        ['ファネル', '候補 100 冊内に残る割合', f"{D['funnel']['n'][2] / D['funnel']['n'][0]:.5f}",
         f"{D['funnel']['n'][2]}/{D['funnel']['n'][0]}"] ])

    sd = D['scale_diag']; al = D['alpha_scale']
    rows = []
    for i, av in enumerate(al['alphas']):
        rows.append([av, f"{al['orig'][i]:.4f}", f"{al['zscore'][i]:.4f}",
                     f"{al['orig_ild'][i]:.4f}", f"{al['zscore_ild'][i]:.4f}"])
    wr('table2_alpha_scale.csv',
       ['alpha', '平均関連度_元スケール', '平均関連度_z標準化', 'ILD_元', 'ILD_z'], rows)

    rows = []
    for f in D['frontier']:
        rows.append([f['scale'], f['policy'], f"{f['ild']:.4f}", f"{f['mrr']:.6f}",
                     f"{f['mrr_cond']:.5f}", f"{f['obj']:.6f}",
                     'yes' if f['mrr_cond'] >= m['thresh'] else 'no'])
    wr('table3_validation_frontier.csv',
       ['scale', 'policy', 'ILD', 'MRR', 'MRR_cond', 'obj_old', 'feasible_eps001'], rows)

    tt = D['test_table']
    rows = []
    for i, pol in enumerate(tt['policy']):
        rows.append([pol, f"{tt['mrr'][i]:.6f}", f"{tt['mrr_cond'][i]:.5f}",
                     f"{tt['hit'][i]:.6f}", f"{tt['ild'][i]:.4f}",
                     f"{D['med_rank'][pol]:.1f}", f"{D['rank_meta']['frac_lt10'][pol]:.4f}"])
    wr('table4_test_results.csv',
       ['policy', 'MRR', 'MRR_cond', 'Hit@2', 'ILD', '中央順位', '順位<10 の割合'], rows)

    rows = []
    for b in D['boot']:
        if b['setting'] != 'test_full':
            continue
        rows.append([b['a_pol'], b['b_pol'], b['metric'], f"{b['a']:.6f}", f"{b['b']:.6f}",
                     f"{b['diff']:.6f}", f"{b['lo']:.6f}", f"{b['hi']:.6f}", f"{b['p']:.3f}"])
    wr('table5_test_bootstrap.csv',
       ['a_pol', 'b_pol', 'metric', 'mean_a', 'mean_b', 'diff', 'ci_lo', 'ci_hi', 'p'], rows)

    rows = []
    for k, v in D['sign'].items():
        rows.append([k, v['better'], v['worse'], v['tie'], f"{v['p']:.3e}"])
    md = D['mde']
    rows2 = []
    for k, v in md.items():
        rows2.append([k, f"{v['rr']['rel_mde']:.3f}", f"{v['hit']['rel_mde']:.3f}",
                      f"{v['hit']['rel_mde'] / v['rr']['rel_mde']:.2f}"])
    wr('table6_sign_and_mde.csv', ['contrast', 'better_steps', 'worse_steps', 'ties', 'sign_p'],
       rows)
    wr('table7_mde.csv', ['contrast', 'rel_mde_MRR', 'rel_mde_Hit@2', 'ratio_Hit_over_MRR'], rows2)

    rc = D['recall']
    rows = [[c, f"{s:.4f}", f"{cc:.4f}", f"{b:.4f}", f"{u:.4f}"]
            for c, s, cc, b, u in zip(rc['C'], rc['svd'], rc['cooc'], rc['blend'], rc['union'])]
    wr('table8_recall_curves.csv', ['C', 'svd', 'cooc', 'blend', 'union'], rows)

    rows = []
    for i, st in enumerate(D['funnel']['stage']):
        rows.append([st, D['funnel']['n'][i],
                     f"{D['funnel']['n'][i] / D['funnel']['n'][0]:.5f}"])
    wr('table9_funnel.csv', ['stage', 'rows', 'share'], rows)
    return outs


# ─────────────────────────── ドライバ ───────────────────────────
FIGS = {
    '15.1': fig15_1, '15.2': fig15_2, '15.3': fig15_3, '15.4': fig15_4,
    '15.5': fig15_5, '15.6': fig15_6, '15.7': fig15_7, '15.8': fig15_8,
}

DESCRIPTIONS = {
    '15.1': 'ストーリー（4 つの転回）— 1 枚で論文の主張を追う',
    '15.2': '測定器の粗さ：検定力・目的の内訳・順位分布（RQ2）',
    '15.3': '天井とファネル：選択以前に 99.97% が落ちる（RQ2）',
    '15.4': 'α スケール病理と z 標準化（F4 / RQ3）',
    '15.5': '検証フロンティアと ε-制約：元スケールでは選択不能（RQ1・RQ3）',
    '15.6': 'テストの答え：新目的の選択とブートストラップ（RQ1）',
    '15.7': '検定力の比較：MRR は約 2 倍鋭い（RQ3）',
    '15.8': '候補生成（第 1 段）：reach は選択を触らずに上げられる',
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='論文用の図表を生成する')
    ap.add_argument('which', nargs='*', help='例: 15.6（省略時は全部）')
    ap.add_argument('--list', action='store_true', help='図の一覧を表示')
    ap.add_argument('--no-tables', action='store_true', help='CSV を書かない')
    args = ap.parse_args(argv)

    if args.list:
        for k in FIGS:
            print(f'図{k}  {DESCRIPTIONS[k]}')
        return 0

    D = load_data()
    keys = args.which or list(FIGS)
    for k in keys:
        if k not in FIGS:
            print(f'不明な図番号: {k}（--list で確認）', file=sys.stderr)
            return 1
        out = FIGS[k](D)
        print(f'wrote {out}')
    if not args.no_tables:
        for p in tables(D):
            print(f'wrote {p}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
