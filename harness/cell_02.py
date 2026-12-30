# 図0: 全体パイプライン。差し替える箱（候補生成）だけ枠を太くする。
!pip install -q japanize-matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mp
import japanize_matplotlib  # 日本語表示の文字化けを防止するライブラリ

fig, ax = plt.subplots(figsize=(11.5, 4.4))
ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis('off')

def box(x, y, w, h, text, fc, bold=False, lw=1.0):
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.6',
                 fc=fc, ec='#1c2734', lw=lw))
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=9,
            fontweight='bold' if bold else 'normal')

def arrow(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>', color='#4d5970', lw=1.2))

box(1, 20, 14, 7,  'Amazon Reviews 2023\n(Books, 時系列分割)', '#ecead8')
box(19, 20, 15, 7, '学習カタログ\nSVD 48次元 + 人気', '#ecead8')
box(38, 26, 19, 7, '現行候補生成\n関連度85% + 人気15% → 上位M', '#f3ede1', lw=2.6)
box(38, 14, 19, 7, '二塔検索（学習）\nh_t · e_i → 上位M', '#dce8e6', lw=2.6)
box(61, 20, 16, 7, 'DPP 選択\n(共通・変更なし)', '#ecead8')
box(81, 20, 17, 7, 'マッチド比較\nrecall(C) / Hit / NDCG', '#ecead8')
arrow(15, 23.5, 19, 23.5); arrow(34, 23.5, 38, 29.5); arrow(34, 23.5, 38, 17.5)
arrow(57, 29.5, 61, 23.5); arrow(57, 17.5, 61, 23.5)
arrow(77, 23.5, 81, 23.5)
ax.text(47.5, 8.5, '下流の DPP・ゲート d_t・指標・テスト評価時点は両経路で完全に同一。\n'
        '差は候補生成のみ → 結果の差を「候補生成の差」として解釈できる。',
        ha='center', fontsize=9, color='#4d5970')
ax.set_title('図0: 第1段実験の全体パイプライン', fontsize=11)
fig.tight_layout(); plt.show()