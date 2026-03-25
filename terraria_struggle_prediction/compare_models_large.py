"""
LSTM vs Transformer 性能對比測試 - 大數據集版本
使用 10 個 CSV 文件進行更充分的訓練和評估
"""

import sys
sys.path.append('./src')

import torch
import numpy as np
import glob
import os
from datetime import datetime

from preprocessing import TerrariaDataPreprocessor
from dataset import create_dataloaders
from model import TimeSeriesTransformer, LSTMAttentionClassifier
from train import train_model, evaluate, print_evaluation_report
import config

print("="*70)
print("LSTM vs Transformer 性能對比測試 - 大數據集版本")
print("="*70)

# 設置隨機種子
torch.manual_seed(config.RANDOM_SEED)
np.random.seed(config.RANDOM_SEED)

# ==================== 1. 載入數據 ====================
print("\n[步驟 1] 載入數據...")
data_dir = "../Terraria Dataset/TrainingQ1"
csv_files = glob.glob(os.path.join(data_dir, "*.csv"))[:10]  # 使用 10 個文件

print(f"使用 {len(csv_files)} 個 CSV 文件:")
for f in csv_files:
    print(f"  - {os.path.basename(f)}")

preprocessor = TerrariaDataPreprocessor()
features, labels = preprocessor.process_dataset(csv_files, fit=True)

# ==================== 2. 創建 DataLoader ====================
print("\n[步驟 2] 創建 DataLoader...")
train_loader, test_loader, stats = create_dataloaders(
    features=features,
    labels=labels,
    train_ratio=0.8,
    sequence_length=config.SEQUENCE_LENGTH,
    step_size=config.STEP_SIZE,
    batch_size=64,  # 增大 batch size 以加快訓練
    num_workers=0
)

print(f"\n數據集規模:")
print(f"  - 訓練樣本數: {stats['train_samples']}")
print(f"  - 測試樣本數: {stats['test_samples']}")
print(f"  - 特徵維度: {stats['num_features']}")
print(f"  - Pos Weight: {stats['pos_weight']:.2f}")

# ==================== 3. 訓練 LSTM 模型 ====================
print("\n" + "="*70)
print("訓練模型 1: LSTM-Attention")
print("="*70)

lstm_model = LSTMAttentionClassifier(
    input_dim=stats['num_features'],
    hidden_dim=config.HIDDEN_DIM,
    num_layers=config.NUM_LAYERS,
    dropout=config.DROPOUT
)

print(f"\nLSTM 模型配置:")
print(f"  - Hidden Dim: {config.HIDDEN_DIM}")
print(f"  - Num Layers: {config.NUM_LAYERS}")
print(f"  - Total Params: {sum(p.numel() for p in lstm_model.parameters()):,}")

lstm_history = train_model(
    model=lstm_model,
    train_loader=train_loader,
    test_loader=test_loader,
    num_epochs=20,  # 增加到 20 epochs
    learning_rate=config.LEARNING_RATE,
    pos_weight=stats['pos_weight'],
    device=config.DEVICE,
    checkpoint_dir='./checkpoints/lstm_large',
    early_stopping_patience=7  # 增加 patience
)

# 評估 LSTM
print("\n[評估 LSTM 模型]")
checkpoint = torch.load('./checkpoints/lstm_large/best_model.pth',
                       map_location=config.DEVICE, weights_only=False)
lstm_model.load_state_dict(checkpoint['model_state_dict'])

criterion = torch.nn.BCEWithLogitsLoss()
lstm_metrics, lstm_labels, lstm_preds, lstm_probs = evaluate(
    lstm_model, test_loader, criterion, config.DEVICE
)

print("\n" + "="*70)
print("LSTM 模型評估結果")
print("="*70)
print(f"AUC-ROC:    {lstm_metrics['auc_roc']:.4f}")
print(f"Precision:  {lstm_metrics['precision']:.4f}")
print(f"Recall:     {lstm_metrics['recall']:.4f}")
print(f"F1-Score:   {lstm_metrics['f1_score']:.4f}")
print(f"Accuracy:   {lstm_metrics['accuracy']:.4f}")

# ==================== 4. 訓練 Transformer 模型 ====================
print("\n" + "="*70)
print("訓練模型 2: Transformer")
print("="*70)

transformer_model = TimeSeriesTransformer(
    input_dim=stats['num_features'],
    hidden_dim=config.HIDDEN_DIM,
    num_heads=config.NUM_HEADS,
    num_layers=config.NUM_LAYERS,
    dropout=config.DROPOUT,
    max_seq_len=config.MAX_SEQ_LEN
)

print(f"\nTransformer 模型配置:")
print(f"  - Hidden Dim: {config.HIDDEN_DIM}")
print(f"  - Num Heads: {config.NUM_HEADS}")
print(f"  - Num Layers: {config.NUM_LAYERS}")
print(f"  - Total Params: {sum(p.numel() for p in transformer_model.parameters()):,}")

transformer_history = train_model(
    model=transformer_model,
    train_loader=train_loader,
    test_loader=test_loader,
    num_epochs=20,  # 增加到 20 epochs
    learning_rate=config.LEARNING_RATE,
    pos_weight=stats['pos_weight'],
    device=config.DEVICE,
    checkpoint_dir='./checkpoints/transformer_large',
    early_stopping_patience=7
)

# 評估 Transformer
print("\n[評估 Transformer 模型]")
checkpoint = torch.load('./checkpoints/transformer_large/best_model.pth',
                       map_location=config.DEVICE, weights_only=False)
transformer_model.load_state_dict(checkpoint['model_state_dict'])

transformer_metrics, trans_labels, trans_preds, trans_probs = evaluate(
    transformer_model, test_loader, criterion, config.DEVICE
)

print("\n" + "="*70)
print("Transformer 模型評估結果")
print("="*70)
print(f"AUC-ROC:    {transformer_metrics['auc_roc']:.4f}")
print(f"Precision:  {transformer_metrics['precision']:.4f}")
print(f"Recall:     {transformer_metrics['recall']:.4f}")
print(f"F1-Score:   {transformer_metrics['f1_score']:.4f}")
print(f"Accuracy:   {transformer_metrics['accuracy']:.4f}")

# ==================== 5. 性能對比 ====================
print("\n" + "="*70)
print("性能對比總結 - 大數據集版本 (10 個文件)")
print("="*70)

print(f"\n{'指標':<15s} {'LSTM':>12s} {'Transformer':>12s} {'差異':>10s} {'勝者':>12s}")
print("-" * 65)

metrics_to_compare = [
    ('AUC-ROC', 'auc_roc'),
    ('Precision', 'precision'),
    ('Recall', 'recall'),
    ('F1-Score', 'f1_score'),
    ('Accuracy', 'accuracy')
]

lstm_wins = 0
transformer_wins = 0

for name, key in metrics_to_compare:
    lstm_val = lstm_metrics[key]
    trans_val = transformer_metrics[key]
    diff = trans_val - lstm_val

    if lstm_val > trans_val:
        winner = "LSTM ✓"
        lstm_wins += 1
    elif trans_val > lstm_val:
        winner = "Transformer ✓"
        transformer_wins += 1
    else:
        winner = "平手"

    print(f"{name:<15s} {lstm_val:>12.4f} {trans_val:>12.4f} {diff:>+10.4f} {winner:>12s}")

print("\n" + "="*70)
print(f"總結: LSTM 勝 {lstm_wins} 項, Transformer 勝 {transformer_wins} 項")
print("="*70)

# ==================== 6. 與小數據集對比 ====================
print(f"\n數據集規模影響分析:")
print(f"  小數據集 (3 文件):  LSTM AUC=0.6016, Transformer AUC=0.6121")
print(f"  大數據集 (10 文件): LSTM AUC={lstm_metrics['auc_roc']:.4f}, Transformer AUC={transformer_metrics['auc_roc']:.4f}")

auc_improvement_lstm = lstm_metrics['auc_roc'] - 0.6016
auc_improvement_trans = transformer_metrics['auc_roc'] - 0.6121

print(f"\n  LSTM 提升:        {auc_improvement_lstm:+.4f} ({auc_improvement_lstm/0.6016*100:+.1f}%)")
print(f"  Transformer 提升: {auc_improvement_trans:+.4f} ({auc_improvement_trans/0.6121*100:+.1f}%)")

if auc_improvement_trans > auc_improvement_lstm:
    print(f"\n  → Transformer 從更多數據中獲益更多（符合預期）")
else:
    print(f"\n  → LSTM 從更多數據中獲益更多（出乎意料）")

# ==================== 7. 詳細評估報告 ====================
print("\n" + "="*70)
print("LSTM 詳細評估報告")
print("="*70)
print_evaluation_report(lstm_labels, lstm_preds, lstm_probs)

print("\n" + "="*70)
print("Transformer 詳細評估報告")
print("="*70)
print_evaluation_report(trans_labels, trans_preds, trans_probs)

# ==================== 8. 最終建議 ====================
print("\n" + "="*70)
print("最終建議")
print("="*70)

if transformer_metrics['auc_roc'] > lstm_metrics['auc_roc']:
    auc_diff = transformer_metrics['auc_roc'] - lstm_metrics['auc_roc']
    print(f"✓ Transformer 表現更好 (AUC 高 {auc_diff:.4f})")
    print("\n專題建議:")
    print("  1. 使用 Transformer 作為主要模型")
    print("  2. 在報告中強調 Self-Attention 的優勢")
    print("  3. 用梯度方法提取 Attention 進行可解釋性分析")
else:
    auc_diff = lstm_metrics['auc_roc'] - transformer_metrics['auc_roc']
    print(f"✓ LSTM 表現更好 (AUC 高 {auc_diff:.4f})")
    print("\n專題建議:")
    print("  1. 使用 LSTM-Attention 作為主要模型")
    print("  2. 在報告中強調高 Recall 的價值（不漏掉掙扎事件）")
    print("  3. Attention 權重可直接提取，可解釋性更強")

print("\n無論選擇哪個模型，都要:")
print("  - 在報告中展示兩個模型的對比")
print("  - 分析為什麼某個模型更適合此任務")
print("  - 提供詳細的可解釋性分析")

print("\n" + "="*70)
print("測試完成！")
print(f"結果已保存至 ./checkpoints/lstm_large/ 和 ./checkpoints/transformer_large/")
print("="*70 + "\n")
