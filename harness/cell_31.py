# 既存の TwoTower クラスと Adam オプティマイザを利用して、高度な Negative Sampling で学習を回すデモ
rng_adv = np.random.default_rng(TT_CFG['seed'] + 99)
adv_model = TwoTower(F, TT_CFG, rng_adv)
sampler = AdvancedNegativeSampler(tau=TT_CFG['tau'], hard_negative_factor=1.5)

# Adam のモーメンタム初期化
m_adam_adv = {k: np.zeros_like(x) for k, x in adv_model.pack().items()}
v_adam_adv = {k: np.zeros_like(x) for k, x in m_adam_adv.items()}

print("高度な Negative Sampling を用いた追加学習を開始します...")
adv_step = 0
for ep in range(2): # デモ用に短時間(2エポック)で検証
    order = order_rng.permutation(len(train_ev))
    losses = []

    for lo in range(0, len(order), batch_eff):
        sel = order[lo:lo + batch_eff]
        pos_idx = train_ev[sel][:, :2]
        tgt = train_ev[sel][:, 2]
        Bn = len(sel)
        if Bn < 16: # バッチサイズが極端に小さい場合はスキップ
            continue

        # 1. ユーザー＆アイテム表現の抽出
        Uin, H, U = batch_user_vec(adv_model, train_seqs, pos_idx, TT_CFG['max_hist'])

        # 正例アイテムの埋め込み
        Vn_pos = adv_model.E[tgt]

        # 静的負例アイテムのサンプリング
        negs = order_rng.choice(len(q_neg), size=(Bn, TT_CFG['negs']), p=q_neg)
        Vn_neg = adv_model.E[negs]

        # 人気分布確率の抽出
        q_neg_pos = q_neg[tgt]
        q_neg_neg = q_neg[negs]

        # 重複/既読マスク用ダミー（バッチサイズの形状に合わせる）
        dup_mask = np.zeros((Bn, Bn * (1 + TT_CFG['negs'])), dtype=bool)

        # 2. 損失と高度な負例サンプリング勾配の計算
        loss_val, grad_weights, logits_pool, items_pool = sampler.compute_loss(
            U, Vn_pos, Vn_neg, q_neg_pos, q_neg_neg, dup_mask
        )
        losses.append(loss_val)

        # 3. バックプロパゲーションと勾配の逆伝播
        grad_weights /= Bn

        # アイテム塔の勾配 E
        gE = np.zeros_like(adv_model.E)
        # ユーザーとアイテムプール全体に対して累積
        # 重み行列 (Bn, Bn * (1+K_neg)) を元に items_pool (Bn, 1+K_neg, D) へ反映
        gV_pool = grad_weights.reshape(Bn, Bn, 1 + TT_CFG['negs'])[..., None] * U[:, None, None, :] / sampler.tau
        # フラットにして E に加算
        flat_items = np.concatenate([tgt[:, None], negs], axis=1) # (Bn, 1+K_neg)
        for b in range(Bn):
            np.add.at(gE, flat_items[b], gV_pool[b].reshape(-1, TT_CFG['dim']))

        # ユーザー塔の勾配 U
        gU_pool = grad_weights.reshape(Bn, Bn, 1 + TT_CFG['negs'])[..., None] * adv_model.E[flat_items][None, ...]
        gU = gU_pool.sum(axis=(1, 2)) / sampler.tau

        gW2 = H.T @ gU
        gb2 = gU.sum(0)
        gH = gU @ adv_model.W2.T
        gUin = gH * (H > 0)
        gW1 = Uin.T @ gUin
        gb1 = gUin.sum(0)

        grads = dict(E=gE, W1=gW1, W2=gW2, b1=gb1, b2=gb2)

        # 4. Adamオプティマイザの適用
        adv_step += 1
        for k, g in grads.items():
            m_adam_adv[k] = BETA1 * m_adam_adv[k] + (1 - BETA1) * g
            v_adam_adv[k] = BETA2 * v_adam_adv[k] + (1 - BETA2) * g * g
            mh = m_adam_adv[k] / (1 - BETA1 ** adv_step)
            vh = v_adam_adv[k] / (1 - BETA2 ** adv_step)
            setattr(adv_model, k, getattr(adv_model, k) - TT_CFG['lr'] * mh / (np.sqrt(vh) + EPS_ADAM))

        adv_model.E = unit_rows(adv_model.E)

    val_recall = tt_val_recall(adv_model, 100)
    print(f"[Advanced Negatives] Epoch {ep+1} - Loss: {np.mean(losses):.4f} - Val Recall@100: {val_recall:.4f}")