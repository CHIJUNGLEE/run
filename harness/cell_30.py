import numpy as np

class AdvancedNegativeSampler:
    """
    In-batch Negatives と、温度パラメータ調整による擬似的な Hard Negative Mining を処理する損失計算クラス
    """
    def __init__(self, tau=0.1, hard_negative_factor=1.2):
        self.tau = tau
        # ハードネガティブ（スコアが高い負例）の勾配を強調するためのスケーリング係数
        self.hard_negative_factor = hard_negative_factor

    def compute_loss(self, U, Vn_pos, Vn_neg, q_neg_pos, q_neg_neg, dup_mask):
        """
        Args:
            U: ユーザーベクトル (B, D)
            Vn_pos: 正例アイテムのベクトル (B, D)
            Vn_neg: 静的にサンプリングされた人気アイテムのベクトル (B, K_neg, D)
            q_neg_pos: 正例アイテムの人気分布確率 (B,)
            q_neg_neg: 負例アイテムの人気分布確率 (B, K_neg)
            dup_mask: ユーザーが既読、または重複しているアイテムをマスクするための boolean 配列 (B, K_total)
        """
        Bn, D = U.shape
        K_neg = Vn_neg.shape[1]

        # 1. すべてのユニークな候補アイテムプールをミニバッチ内で構築
        # 正例 (B,) と 静的負例 (B, K_neg) を結合して (B, 1 + K_neg) とする
        items_pool = np.concatenate([Vn_pos[:, None, :], Vn_neg], axis=1) # (B, 1 + K_neg, D)

        # 2. 全ペアのスコア（内積）行列を計算
        # ユーザー(B, D) × 全候補(B, 1 + K_neg, D)
        # logits_pool[b, i, j] = ユーザー b と、ユーザー i の候補 j との類似度スコア
        logits_pool = np.einsum('ad,bkd->abk', U, items_pool) / self.tau # (B, B, 1 + K_neg)

        # 軸を平坦化して、各ユーザー b に対して B * (1 + K_neg) 個の総候補に対する logits に変形
        logits = logits_pool.reshape(Bn, Bn * (1 + K_neg))

        # 各ユーザー b にとっての「自プレイスメントの正例」のインデックスは b * (1 + K_neg) + 0
        pos_indices = np.arange(Bn) * (1 + K_neg)

        # 3. 人気度偏向 (logQ) 補正ベクトルの作成
        log_q_pool = np.concatenate([q_neg_pos[:, None], q_neg_neg], axis=1) # (B, 1 + K_neg)
        log_q = np.log(log_q_pool.ravel() + 1e-12)

        # 負例の logits に対して logQ 補正を適用
        logits_corrected = logits.copy()
        logits_corrected -= log_q[None, :]

        # 自分自身の正例に対しては、logQ補正をキャンセル、またはマスク重複処理
        # 重複マスクの適用（ユーザーが過去に接触した、または当バッチ内で意図しないリークを防ぐ）
        for b in range(Bn):
            # 同一バッチ内の他ユーザーの正例が、自ユーザーの既読である場合のマスク処理
            # (簡易実装として、スコアを大幅に下げる)
            dup_indices = np.where(dup_mask[b])[0]
            if len(dup_indices) > 0:
                logits_corrected[b, dup_indices] = -1e9

        # 4. 数値的安定化のための Max Subtraction
        logits_max = logits_corrected.max(axis=1, keepdims=True)
        logits_corrected -= logits_max

        # 5. Softmax 確率の計算
        exp_logits = np.exp(logits_corrected)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

        # 6. 損失（負の対数尤度）の計算
        loss = -np.log(np.maximum(probs[np.arange(Bn), pos_indices], 1e-12)).mean()

        # 7. Hard Negative Mining の適用
        # モデルが「簡単」と判定している負例（確率が非常に低い負例）の重みを小さくし、
        # 難度の高い「紛らわしい負例（確率が高い負例）」の重みを相対的に強調する
        grad_weights = probs.copy()
        grad_weights[np.arange(Bn), pos_indices] -= 1.0

        # スコア上位（難易度の高い負例）に対して、スケーリングをかける
        hard_mask = (probs > (1.0 / (Bn * (1 + K_neg))))
        grad_weights[hard_mask] *= self.hard_negative_factor

        return loss, grad_weights, logits_pool, items_pool

print("AdvancedNegativeSampler クラスの定義が完了しました。")