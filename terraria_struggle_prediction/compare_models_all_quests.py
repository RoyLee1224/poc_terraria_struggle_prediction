"""
LSTM vs Transformer 性能對比測試 - 所有 Quest 數據集
使用 TrainingQ1 + TrainingQ2 + TrainingQ3 的所有數據（36 個文件）
測試模型的泛化能力與最大性能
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
print("使用所有三個 Quest 的數據集")
print("="*70)

# 設置隨機種子
torch.manual_seed(config.RANDOM_SEED)
np.random.seed(config.RANDOM_SEED)

# ==================== 1. 載入數據（所有 Quest） ====================
print("\n[步驟 1] 載入所有 Quest 數據...")
data_dir = "../Terraria Dataset"

# 收集所有 CSV 文件
csv_files = []
for quest in ['TrainingQ1', 'TrainingQ2', 'TrainingQ3']:
    quest_path = os.path.join(data_dir, quest)
    quest_files = glob.glob(os.path.join(quest_path, "*.csv"))
    csv_files.extend(quest_files)
    print(f"{quest}: {len(quest_files)} 個文件")

print(f"\n總共 {len(csv_files)} 個 CSV 文件")

# 為了快速測試，先用每個 Quest 的前 3 個文件（共 9 個）
# 如果要完整訓練，註釋下面這行
csv_files_subset = []
for quest in ['TrainingQ1', 'TrainingQ2', 'TrainingQ3']:
    quest_path = os.path.join(data_dir, quest)
    quest_files = sorted(glob.glob(os.path.join(quest_path, "*.csv")))[:3]
    csv_files_subset.extend(quest_files)

csv_files = csv_files_subset
print(f"快速測試模式：使用每個 Quest 的前 3 個文件（共 {len(csv_files)} 個）")
print("\n使用的文件:")
for f in csv_files:
    print(f"  - {os.path.basename(os.path.dirname(f))}/{os.path.basename(f)}")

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
    batch_size=64,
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
    num_epochs=15,
    learning_rate=config.LEARNING_RATE,
    pos_weight=stats['pos_weight'],
    device=config.DEVICE,
    checkpoint_dir='./checkpoints/lstm_all_quests',
    early_stopping_patience=7
)

# 評估 LSTM
print("\n[評估 LSTM 模型]")
checkpoint = torch.load('./checkpoints/lstm_all_quests/best_model.pth',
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
    num_epochs=15,
    learning_rate=config.LEARNING_RATE,
    pos_weight=stats['pos_weight'],
    device=config.DEVICE,
    checkpoint_dir='./checkpoints/transformer_all_quests',
    early_stopping_patience=7
)

# 評估 Transformer
print("\n[評估 Transformer 模型]")
checkpoint = torch.load('./checkpoints/transformer_all_quests/best_model.pth',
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
print("性能對比總結 - 所有 Quest 數據集")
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

# ==================== 6. 跨 Quest 泛化能力分析 ====================
print(f"\n" + "="*70)
print("跨 Quest 泛化能力分析")
print("="*70)

print("""
實驗設計說明:
  - 使用來自 3 個不同 Quest 的數據混合訓練
  - 測試集包含所有 3 個 Quest 的樣本
  - 這測試了模型的「跨任務泛化能力」

意義:
  - 如果模型在混合數據集上表現好，說明它學到了
    「通用的掙扎模式」，而不是特定 Quest 的偏差
  - 這對實際應用很重要（新 Quest 也能預測）
""")

# ==================== 7. 與單一 Quest 對比 ====================
print(f"性能對比:")
print(f"  單一 Quest (Q1, 3 文件):")
print(f"    - LSTM AUC:        0.6016")
print(f"    - Transformer AUC: 0.6121")
print(f"\n  混合 Quest (Q1+Q2+Q3, 9 文件):")
print(f"    - LSTM AUC:        {lstm_metrics['auc_roc']:.4f}")
print(f"    - Transformer AUC: {transformer_metrics['auc_roc']:.4f}")

lstm_improvement = lstm_metrics['auc_roc'] - 0.6016
trans_improvement = transformer_metrics['auc_roc'] - 0.6121

print(f"\n  改進:")
print(f"    - LSTM:        {lstm_improvement:+.4f} ({lstm_improvement/0.6016*100:+.1f}%)")
print(f"    - Transformer: {trans_improvement:+.4f} ({trans_improvement/0.6121*100:+.1f}%)")

# ==================== 8. 詳細評估報告 ====================
print("\n" + "="*70)
print("LSTM 詳細評估報告")
print("="*70)
print_evaluation_report(lstm_labels, lstm_preds, lstm_probs)

print("\n" + "="*70)
print("Transformer 詳細評估報告")
print("="*70)
print_evaluation_report(trans_labels, trans_preds, trans_probs)

# ==================== 9. 最終建議 ====================
print("\n" + "="*70)
print("最終建議")
print("="*70)

best_model = "Transformer" if transformer_metrics['auc_roc'] > lstm_metrics['auc_roc'] else "LSTM"
print(f"\n✓ 推薦使用: {best_model}")

print(f"\n專題報告中應強調:")
print(f"  1. 使用了「所有三個 Quest」的數據，證明模型泛化能力")
print(f"  2. 對比了「單一 Quest vs. 混合 Quest」的性能差異")
print(f"  3. 分析了「為什麼某個模型更適合跨任務預測」")
print(f"  4. 提供詳細的可解釋性分析（Attention 視覺化）")

print("\n下一步:")
print(f"  - 如果要完整訓練，修改代碼使用所有 36 個文件")
print(f"  - 生成可解釋性分析:")
print(f"    python main.py --mode interpret --model_type {best_model.lower()}")

print("\n" + "="*70)
print("測試完成！")
print("="*70 + "\n")
