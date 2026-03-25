"""
LSTM vs Transformer 性能對比測試
使用少量真實數據快速訓練兩個模型，比較性能差異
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
print("LSTM vs Transformer 性能對比測試")
print("="*70)

# 設置隨機種子
torch.manual_seed(config.RANDOM_SEED)
np.random.seed(config.RANDOM_SEED)

# ==================== 1. 載入數據 ====================
print("\n[步驟 1] 載入數據...")
data_dir = "../Terraria Dataset/TrainingQ1"
csv_files = glob.glob(os.path.join(data_dir, "*.csv"))[:3]  # 只用 3 個文件快速測試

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
    batch_size=32,
    num_workers=0
)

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

lstm_history = train_model(
    model=lstm_model,
    train_loader=train_loader,
    test_loader=test_loader,
    num_epochs=10,  # 快速測試只用 10 個 epoch
    learning_rate=config.LEARNING_RATE,
    pos_weight=stats['pos_weight'],
    device=config.DEVICE,
    checkpoint_dir='./checkpoints/lstm',
    early_stopping_patience=5
)

# 評估 LSTM
print("\n[評估 LSTM 模型]")
checkpoint = torch.load('./checkpoints/lstm/best_model.pth', map_location=config.DEVICE, weights_only=False)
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

transformer_history = train_model(
    model=transformer_model,
    train_loader=train_loader,
    test_loader=test_loader,
    num_epochs=10,  # 快速測試只用 10 個 epoch
    learning_rate=config.LEARNING_RATE,
    pos_weight=stats['pos_weight'],
    device=config.DEVICE,
    checkpoint_dir='./checkpoints/transformer',
    early_stopping_patience=5
)

# 評估 Transformer
print("\n[評估 Transformer 模型]")
checkpoint = torch.load('./checkpoints/transformer/best_model.pth', map_location=config.DEVICE, weights_only=False)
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
print("性能對比總結")
print("="*70)

print(f"\n{'指標':<15s} {'LSTM':>12s} {'Transformer':>12s} {'勝者':>10s}")
print("-" * 55)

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

    if lstm_val > trans_val:
        winner = "LSTM ✓"
        lstm_wins += 1
    elif trans_val > lstm_val:
        winner = "Transformer ✓"
        transformer_wins += 1
    else:
        winner = "平手"

    print(f"{name:<15s} {lstm_val:>12.4f} {trans_val:>12.4f} {winner:>10s}")

print("\n" + "="*70)
print(f"總結: LSTM 勝 {lstm_wins} 項, Transformer 勝 {transformer_wins} 項")
print("="*70)

# ==================== 6. 模型參數量對比 ====================
print(f"\n模型複雜度對比:")

lstm_params = sum(p.numel() for p in lstm_model.parameters() if p.requires_grad)
trans_params = sum(p.numel() for p in transformer_model.parameters() if p.requires_grad)

print(f"  LSTM 參數量:        {lstm_params:,}")
print(f"  Transformer 參數量: {trans_params:,}")
print(f"  差異:              {abs(trans_params - lstm_params):,} ({(trans_params/lstm_params - 1)*100:.1f}%)")

# ==================== 7. 建議 ====================
print("\n" + "="*70)
print("建議")
print("="*70)

if lstm_metrics['auc_roc'] > transformer_metrics['auc_roc']:
    print("✓ LSTM 在此數據集上表現更好！")
    print("\n可能原因:")
    print("  - LSTM 的 Attention 機制更直觀，容易訓練")
    print("  - 數據量較小，Transformer 容易過擬合")
    print("  - LSTM 的歸納偏置(inductive bias)更適合此任務")
    print("\n建議:")
    print("  - 專題使用 LSTM-Attention 作為主要模型")
    print("  - 可視化 Attention 權重更容易（直接提取）")
else:
    print("✓ Transformer 在此數據集上表現更好！")
    print("\n可能原因:")
    print("  - Self-Attention 更好地捕捉長距離依賴")
    print("  - 並行計算效率更高")
    print("  - 對複雜時序模式建模能力更強")
    print("\n建議:")
    print("  - 專題使用 Transformer 作為主要模型")
    print("  - 需要用梯度方法提取 Attention 近似值")

print("\n注意: 這只是快速測試（10 epochs, 3 個文件）")
print("完整訓練建議使用所有數據 + 50 epochs")
print("="*70 + "\n")
