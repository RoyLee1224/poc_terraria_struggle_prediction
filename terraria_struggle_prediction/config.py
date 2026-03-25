"""
配置文件 - Terraria 玩家掙扎預測專題
包含所有超參數與路徑設定
"""

import torch

# ==================== 數據路徑配置 ====================
DATA_DIR = "../Terraria Dataset"
QUEST_DIRS = ["TrainingQ1", "TrainingQ2", "TrainingQ3"]
RESULTS_DIR = "./results"
CHECKPOINT_DIR = "./checkpoints"

# ==================== 數據預處理配置 ====================
# 數值型特徵（需要標準化）
NUMERICAL_FEATURES = [
    'X', 'Y', 'Current Health', 'Number Of Times Died',
    'Enemies Killed', 'Torch'  # Torch 等物品計數也視為數值
]

# 類別型特徵（需要編碼）
CATEGORICAL_FEATURES = [
    'Tile at Location',
    'Control Binding Used',
    'Item Held By Player'
]

# 布林型特徵（直接轉為 0/1）
BOOLEAN_FEATURES = [
    'Quest Started', 'Quest Completed',
    'Chatting With NPC', 'Player Hitting Enemy',
    'Using MineCart'
]

# UI 交互特徵（特殊處理）
UI_FEATURE = 'UI Interaction'

# 目標變數
TARGET_COLUMN = 'Struggled'
TYPE_COLUMN = 'Type'  # 認知 vs. 操作型掙扎
SEVERITY_COLUMN = 'Severity'

# ==================== 時間序列配置 ====================
SEQUENCE_LENGTH = 60  # 每個樣本包含 60 個時間步（約 1 秒遊戲時間）
STEP_SIZE = 30  # 滑動窗口步長（50% 重疊）

# ==================== 模型配置 ====================
# Transformer 超參數
HIDDEN_DIM = 128  # 隱藏層維度
NUM_HEADS = 4  # Multi-Head Attention 的頭數
NUM_LAYERS = 3  # Transformer Encoder 層數
DROPOUT = 0.2  # Dropout 比例
MAX_SEQ_LEN = SEQUENCE_LENGTH  # 最大序列長度

# ==================== 訓練配置 ====================
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10  # Early Stopping 容忍度

# 類別不平衡處理（根據數據集實際比例調整）
# pos_weight = (num_negative_samples / num_positive_samples)
# 假設掙扎樣本約佔 10%，則 pos_weight ≈ 9.0
POS_WEIGHT = 9.0  # 這個值會在數據加載後動態計算

# 訓練/測試集切分比例（按時間順序切分）
TRAIN_RATIO = 0.8

# ==================== 設備配置 ====================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

# ==================== 隨機種子（確保可重現性） ====================
RANDOM_SEED = 42

# ==================== 可視化配置 ====================
ATTENTION_VIS_SAMPLES = 5  # 要視覺化的樣本數量
FEATURE_IMPORTANCE_TOP_K = 10  # 顯示前 K 個重要特徵

print(f"[CONFIG] 使用設備: {DEVICE}")
print(f"[CONFIG] 序列長度: {SEQUENCE_LENGTH}, 步長: {STEP_SIZE}")
print(f"[CONFIG] 模型維度: Hidden={HIDDEN_DIM}, Heads={NUM_HEADS}, Layers={NUM_LAYERS}")
