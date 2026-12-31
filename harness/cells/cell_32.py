# 高度な負例サンプラーを適用したモデル (adv_model) のテストデータ評価
print("--- 高度なサンプラー適用モデル (adv_model) の検証Recall@100 ---")
final_val_recall = tt_val_recall(adv_model, 100)
print(f"Validation Recall@100 (Advanced Negatives): {final_val_recall:.4f}")

# 元の二塔モデルとの比較結果を表示
print(f"元の二塔モデルの検証Recall@100 (エポック2): {best_val:.4f}")
