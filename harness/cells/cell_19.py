# 8.2 学習の実装（train のみ。検証は recall@100 の算出にのみ使用）。
def build_events(df, min_hist):
    # 利用者ごとのカタログ内時系列から (系列ID, 位置, 正解) を作る。
    seqs, ev = [], []
    for u, g in (df[df.parent_asin.isin(ix)]
                 .sort_values(['timestamp', 'parent_asin'])
                 .groupby('user_id', sort=False)):
        seq = g.parent_asin.map(ix).to_numpy(dtype=np.int64)
        if len(seq) <= min_hist:
            continue
        base = len(seqs); seqs.append(seq)
        for pos in range(min_hist, len(seq)):
            ev.append((base, pos, int(seq[pos])))
    return seqs, np.asarray(ev, dtype=np.int64)

def unit_rows(X):
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.maximum(n, 1e-12)

class TwoTower:
    def __init__(self, F0, cfg, rng):
        self.cfg = cfg
        self.E = F0.astype(np.float64).copy()
        self.W1 = rng.normal(0, .05, (cfg['dim'], cfg['hidden']))
        self.W2 = rng.normal(0, 1 / np.sqrt(cfg['hidden']), (cfg['hidden'], cfg['dim']))
        self.b1 = np.zeros(cfg['hidden']); self.b2 = np.zeros(cfg['dim'])
    def user_vec(self, hist):
        u = self.E[np.asarray(hist)].mean(axis=0)
        return np.maximum(u @ self.W1 + self.b1, 0) @ self.W2 + self.b2
    def pack(self):
        return {k: getattr(self, k).copy() for k in ('E', 'W1', 'W2', 'b1', 'b2')}
    def unpack(self, p):
        for k in ('E', 'W1', 'W2', 'b1', 'b2'):
            setattr(self, k, p[k].copy())

def batch_user_vec(mdl, seqs, pos_idx, max_len):
    # (B,2) の (系列ID, 位置) から利用者ベクトルを一括計算（pad→マスク平均→MLP）。
    Bn = len(pos_idx)
    P = np.full((Bn, max_len), -1, dtype=np.int64)
    msk = np.zeros((Bn, max_len), dtype=bool)
    for b, (s, pos) in enumerate(pos_idx):
        h = seqs[s][max(0, pos - max_len):pos]
        P[b, max_len - len(h):] = h
        msk[b, max_len - len(h):] = True
    Uin = (mdl.E[np.maximum(P, 0)] * msk[..., None]).sum(1) / np.maximum(msk.sum(1, keepdims=True), 1)
    H = np.maximum(Uin @ mdl.W1 + mdl.b1, 0)
    return Uin, H, H @ mdl.W2 + mdl.b2

rng_tt = np.random.default_rng(TT_CFG['seed'])
model = TwoTower(F, TT_CFG, rng_tt)
train_seqs, train_ev = build_events(train, TT_CFG['min_hist_train'])
batch_eff = int(min(TT_CFG['batch'], max(256, len(train_ev) // 8)))
print(f'train イベント数: {len(train_ev):,}  実効バッチ: {batch_eff}')

vc = train.parent_asin.value_counts()
q_neg = vc.reindex(list(ix.keys())).fillna(1e-6).to_numpy()
q_neg = q_neg / q_neg.sum()
assert np.isfinite(q_neg).all() and abs(q_neg.sum() - 1) < 1e-6

val_state = {}
for u, g in (train[train.user_id.isin(val.user_id.unique())]
             .sort_values(['timestamp', 'parent_asin']).groupby('user_id')):
    seqix = [ix[a] for a in g.parent_asin if a in ix]
    if len(seqix) < TT_CFG['min_hist_train'] + 1:
        continue
    seen = set(seqix)
    gv = val[val.user_id == u].sort_values(['timestamp', 'parent_asin'])
    tg = [ix[a] for a in gv.parent_asin if a in ix and ix[a] not in seen]
    if tg:
        val_state[u] = (seqix, seen, tg)
assert val_state, '検証イベントがありません'

def tt_val_recall(mdl, c=100):
    En = unit_rows(mdl.E)
    hit = n = 0
    for u, (seqix, seen, tg) in val_state.items():
        s = En @ mdl.user_vec(seqix[-TT_CFG['max_hist']:])
        s[list(seen)] = -np.inf
        k = min(c, int(np.isfinite(s).sum()))
        if k > 0:
            idx = np.argpartition(s, len(s) - k)[len(s) - k:]
            hit += len(set(idx.tolist()).intersection(tg))
        n += len(tg)
    return hit / n if n else np.nan

BETA1, BETA2, EPS_ADAM = .9, .999, 1e-8
m_adam = {k: np.zeros_like(x) for k, x in model.pack().items()}
v_adam = {k: np.zeros_like(x) for k, x in m_adam.items()}
step = 0
order_rng = np.random.default_rng(TT_CFG['seed'] + 2)
epoch_log, best_val, best_pack, best_epoch = [], -1., None, -1
for ep in range(TT_CFG['epochs']):
    order = order_rng.permutation(len(train_ev))
    losses = []
    for lo in range(0, len(order), batch_eff):
        sel = order[lo:lo + batch_eff]
        pos_idx = train_ev[sel][:, :2]; tgt = train_ev[sel][:, 2]
        Bn = len(sel)
        Uin, H, U = batch_user_vec(model, train_seqs, pos_idx, TT_CFG['max_hist'])
        negs = order_rng.choice(len(q_neg), size=(Bn, TT_CFG['negs']), p=q_neg)
        items = np.concatenate([tgt[:, None], negs], axis=1)
        Vn = unit_rows(model.E[items])
        logits = np.einsum('bd,bkd->bk', U, Vn) / TT_CFG['tau']
        dup = (items == tgt[:, None]); dup[:, 0] = False
        logits[dup] = -1e9
        logits[:, 1:] -= np.log(q_neg[items[:, 1:]] + 1e-12)
        logits -= logits.max(axis=1, keepdims=True)
        p_soft = np.exp(logits); p_soft /= p_soft.sum(1, keepdims=True)
        losses.append(float(-np.log(np.maximum(p_soft[np.arange(Bn), 0], 1e-12)).mean()))
        dl = p_soft.copy(); dl[np.arange(Bn), 0] -= 1; dl /= Bn; dl[dup] = 0
        gV = dl[..., None] * U[:, None, :] / TT_CFG['tau']
        gE = np.zeros_like(model.E)
        np.add.at(gE, items.ravel(), gV.reshape(-1, TT_CFG['dim']))
        gU = (dl[..., None] * Vn).sum(1) / TT_CFG['tau']
        gW2 = H.T @ gU; gb2 = gU.sum(0)
        gH = gU @ model.W2.T
        gUin = gH * (H > 0)
        gW1 = Uin.T @ gUin; gb1 = gUin.sum(0)
        grads = dict(E=gE, W1=gW1, W2=gW2, b1=gb1, b2=gb2)
        step += 1
        for k, g in grads.items():
            m_adam[k] = BETA1 * m_adam[k] + (1 - BETA1) * g
            v_adam[k] = BETA2 * v_adam[k] + (1 - BETA2) * g * g
            mh = m_adam[k] / (1 - BETA1 ** step)
            vh = v_adam[k] / (1 - BETA2 ** step)
            setattr(model, k, getattr(model, k) - TT_CFG['lr'] * mh / (np.sqrt(vh) + EPS_ADAM))
        model.E = unit_rows(model.E)
    epoch_log.append(dict(epoch=ep + 1, train_loss=float(np.mean(losses)),
                          val_recall100=tt_val_recall(model, 100)))
    print(f"epoch {ep+1}/{TT_CFG['epochs']}  loss={epoch_log[-1]['train_loss']:.4f}  "
          f"val_recall@100={epoch_log[-1]['val_recall100']:.4f}")
    if epoch_log[-1]['val_recall100'] > best_val:
        best_val, best_pack, best_epoch = epoch_log[-1]['val_recall100'], model.pack(), ep + 1
assert epoch_log[-1]['train_loss'] < epoch_log[0]['train_loss'] + 1e-6, '学習損失が減少していません'
if best_pack is not None:
    model.unpack(best_pack)
val_curve_df = pd.DataFrame(epoch_log)
print(f'採用エポック: {best_epoch}（検証 recall@100 = {best_val:.4f}）')

# 図5: 学習曲線（損失と検証recall）。
fig, axl = plt.subplots(figsize=(7.5, 4))
axl.plot(val_curve_df.epoch, val_curve_df.train_loss, 'o-', color='#3d7e7a', label='train loss')
axl.set_xlabel('epoch'); axl.set_ylabel('train loss', color='#3d7e7a')
axr = axl.twinx()
axr.plot(val_curve_df.epoch, val_curve_df.val_recall100, 's--', color='#a86343', label='val recall@100')
axr.set_ylabel('val recall@100', color='#a86343')
axl.axvline(best_epoch, color='#4d5970', ls=':', label=f'採用エポック={best_epoch}')
axl.set_title('図5: 学習曲線（モデル選択は検証recall@100のみで実施）')
h1, l1 = axl.get_legend_handles_labels(); h2, l2 = axr.get_legend_handles_labels()
axl.legend(h1 + h2, l1 + l2, loc='best')
fig.tight_layout(); plt.show()