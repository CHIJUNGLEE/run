# 図4: 二塔モデルの構成と、既存部品との接続。
fig, ax = plt.subplots(figsize=(11.5, 5.2))
ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis('off')

def box2(x, y, w, h, text, fc, fs=9, bold=False):
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.6', fc=fc, ec='#1c2734'))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal')

def arr(x1, y1, x2, y2, dashed=False):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>', color='#4d5970', lw=1.2,
                                linestyle='--' if dashed else '-'))

box2(2, 30, 20, 6, '利用者の直近 20 冊\n（学習カタログ内, 時刻順）', '#ecead8')
box2(28, 30, 18, 6, 'アイテム塔 E で参照\nE は学習で更新', '#dce8e6')
box2(52, 30, 20, 6, '平均ベクトル → FC 2層\n48→64→48（学習）', '#dce8e6')
box2(78, 30, 19, 6, '利用者ベクトル h_t', '#dce8e6')
box2(28, 16, 18, 6, 'アイテム塔 E\n(29,888 × 48)', '#dce8e6')
box2(52, 16, 20, 6, 'スコア s_i = h_t · e_i\n内積 1 回で全書籍分', '#ecead8')
box2(78, 16, 19, 6, '上位 M 冊を候補に\n（既視は除外）', '#ecead8')
arr(22, 33, 28, 33); arr(46, 33, 52, 33); arr(72, 33, 78, 33)
arr(87.5, 30, 70, 22, dashed=True)
arr(46, 19, 52, 19)
arr(72, 19, 78, 19)
box2(10, 2, 40, 6, '損失: sampled softmax\n正例=次にレビューした書籍, 負例64=人気分布から（logQ補正）', '#f3ede1')
box2(58, 2, 39, 6, 'モデル選択: 検証 recall@100 の最良エポック\nテストは §8.4-8.5 で一度だけ使用', '#f3ede1')
arr(30, 8, 30, 16, dashed=True)
arr(78, 8, 78, 16, dashed=True)
ax.set_title('図4: 二塔モデル（青緑=学習される箱）と既存部品との接続', fontsize=11)
fig.tight_layout(); plt.show()

TT_CFG = dict(dim=DIM, hidden=64, tau=0.1, negs=64, batch=2048, epochs=4, lr=5e-3,
              max_hist=20, seed=SEED + 7, min_hist_train=1)
display(pd.DataFrame([TT_CFG]))