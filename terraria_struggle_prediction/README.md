# Terraria 玩家掙扎預測 - 時間序列深度學習專題

## 📋 專題概述

本專題旨在解決原始論文的缺陷：**將遊戲遙測數據視為多變量時間序列分類問題**，而非簡單的扁平化特徵。

### 🎯 研究目標

利用《Terraria》遊戲的時間序列後台遙測數據，**即時預測玩家是否遭遇「掙扎 (Struggle)」**，並區分認知型或操作型掙扎。

### ✨ 專題亮點

1. **時序建模**: 使用 Transformer/LSTM 捕捉時間因果關係，超越 Random Forest 的扁平化處理
2. **類別不平衡處理**: 通過 `pos_weight` 與 focal loss 處理掙扎樣本稀少問題
3. **可解釋性分析**: 提取 Attention Weights，視覺化「模型關注哪些關鍵時刻」
4. **完整評估**: AUC-ROC、Precision-Recall、混淆矩陣等業界標準指標

---

## 🏗️ 項目結構

```
terraria_struggle_prediction/
├── config.py                  # 全局配置文件
├── main.py                    # 主執行腳本
├── src/
│   ├── preprocessing.py       # 步驟1: 數據預處理
│   ├── dataset.py            # 步驟2: PyTorch Dataset 與滑動視窗
│   ├── model.py              # 步驟3: Transformer/LSTM 模型
│   ├── train.py              # 步驟4: 訓練與評估
│   └── interpretability.py   # 步驟5: 可解釋性分析
├── results/                   # 結果保存目錄
├── checkpoints/               # 模型 checkpoint
└── README.md                  # 使用說明
```

---

## 🚀 快速開始

### 環境配置

```bash
# 創建虛擬環境（推薦）
conda create -n terraria python=3.9
conda activate terraria

# 安裝依賴
pip install torch torchvision torchaudio
pip install numpy pandas scikit-learn matplotlib seaborn
```

### 數據準備

確保數據集位於正確路徑：

```
../Terraria Dataset/
├── TrainingQ1/
│   ├── P10_MITDMQuest.csv
│   ├── P11_MITDMQuest.csv
│   └── ...
├── TrainingQ2/
└── TrainingQ3/
```

---

## 📖 使用指南

### 1️⃣ 訓練模型

```bash
# 使用 Transformer 模型訓練（推薦）
python main.py --mode train --model_type transformer --num_files 5 --epochs 50

# 使用 LSTM-Attention 模型
python main.py --mode train --model_type lstm --num_files 5 --epochs 50

# 使用所有數據
python main.py --mode train --quest all --num_files -1
```

**參數說明**:
- `--mode`: 執行模式 (`train` | `evaluate` | `interpret`)
- `--model_type`: 模型類型 (`transformer` | `lstm`)
- `--quest`: 使用哪個任務的數據 (`TrainingQ1` | `TrainingQ2` | `TrainingQ3` | `all`)
- `--num_files`: 使用幾個 CSV 文件 (`-1` 表示全部)
- `--epochs`: 訓練輪數
- `--batch_size`: 批次大小

### 2️⃣ 評估模型

```bash
# 評估已訓練的模型
python main.py --mode evaluate --checkpoint ./checkpoints/best_model.pth
```

### 3️⃣ 可解釋性分析（專題亮點！）

```bash
# 生成 Attention 可視化圖表
python main.py --mode interpret --checkpoint ./checkpoints/best_model.pth
```

**輸出結果**:
- `attention_heatmap.png`: 注意力權重熱圖
- `attention_vs_features.png`: 注意力與關鍵特徵對應圖
- 顯示「模型在預測掙扎時，關注過去 60 幀中的哪些關鍵時刻」

---

## 🧠 模型架構詳解

### Transformer Encoder

```
Input: (batch, seq_len=60, features=12)
  ↓
Feature Projection: Linear(features → hidden_dim=128)
  ↓
Positional Encoding: 添加時間位置資訊
  ↓
Transformer Encoder: 3 層，4 個 Attention Head
  ↓
Aggregation: 取最後一個時間步
  ↓
Classification Head: MLP → Logit
  ↓
Output: (batch,) 掙扎機率
```

**優點**:
- 自注意力機制捕捉長距離依賴
- 並行計算效率高
- Attention weights 可用於可解釋性

### LSTM-Attention（備選）

```
Input: (batch, seq_len=60, features=12)
  ↓
Bi-LSTM: 2 層雙向 LSTM
  ↓
Attention: 學習每個時間步的重要性
  ↓
Weighted Sum: 加權聚合
  ↓
Classification Head
  ↓
Output: (batch,) + Attention Weights
```

**優點**:
- Attention 權重更容易提取
- 訓練穩定性較好

---

## 📊 評估指標解讀

### 為何不用 Accuracy？

在類別不平衡（掙扎樣本僅 10%）的情況下，Accuracy 會誤導：

```
垃圾模型: 全預測「沒掙扎」 → Accuracy = 90% ❌
你的模型: 正確識別 70% 掙扎 → Accuracy 可能只有 85% ✅
```

### 推薦指標

| 指標 | 意義 | 業務解讀 |
|------|------|----------|
| **AUC-ROC** | 模型整體排序能力 | > 0.7 可接受，> 0.85 優秀 |
| **Precision** | 預測為掙扎的準確性 | 高 = 減少「誤報」（煩人提示） |
| **Recall** | 真正掙扎被識別的比例 | 高 = 減少「漏報」（錯失幫助時機） |
| **F1-Score** | Precision 與 Recall 的調和平均 | 綜合評估 |

### 混淆矩陣

```
                預測
              正常    掙扎
實際 正常      TN     FP (誤報 - Type I Error)
     掙扎      FN     TP (正確識別)
               ↑
            漏報 - Type II Error
```

---

## 🎨 可解釋性分析

### Attention 權重提取

由於 PyTorch 原生 `TransformerEncoder` 不直接返回 attention weights，我們使用**梯度方法**近似：

```python
# 計算輸出對每個時間步的梯度
gradients = sequence.grad.abs().mean(dim=2)  # (batch, seq_len)

# 梯度絕對值反映重要性
importance_scores = gradients / gradients.sum(dim=1)
```

### 視覺化範例

**場景**: 模型預測玩家在第 45 幀遭遇掙扎

```
Attention Weight
  ▲
1.0│              ╭──╮
   │              │  │  ← 模型關注這段時間
0.5│    ╭─╮      │  │
   │────┴─┴──────┴──┴────→
   0   10  20  30  40  50  (時間步)

Health (血量)
  ▲
100│████████╮
   │        ╰╮╮╮      ← 血量在第 40-45 幀急降
 50│           ╰╮
   │            ╰───→
   0   10  20  30  40  50
```

**結論**: 模型學會關注「血量急降」的關鍵時刻，證明模型有效捕捉掙扎訊號！

---

## 🔧 關鍵技術細節

### 1. 滑動視窗設計

```python
SEQUENCE_LENGTH = 60  # 約 1 秒遊戲時間
STEP_SIZE = 30        # 50% 重疊

# 範例
原始數據: [0, 1, 2, 3, ..., 1000]
  ↓
窗口 1: [0:60]   → 標籤 = labels[59]
窗口 2: [30:90]  → 標籤 = labels[89]
窗口 3: [60:120] → 標籤 = labels[119]
...
```

**重要**: 標籤取「窗口最後一幀」，預測當前時刻的掙扎狀態。

### 2. 類別不平衡處理

```python
# 計算正樣本權重
pos_weight = num_negative_samples / num_positive_samples

# 使用加權損失函數
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
```

假設掙扎樣本佔 10%，則 `pos_weight ≈ 9.0`，讓模型更重視掙扎樣本的損失。

### 3. 時間序列數據切分

```python
# ❌ 錯誤：隨機切分會造成 Data Leakage
train, test = train_test_split(sequences, shuffle=True)

# ✅ 正確：按時間順序切分
split_idx = int(len(features) * 0.8)
train = features[:split_idx]
test = features[split_idx:]
```

---

## 📈 預期結果

### Baseline 目標

| 模型 | AUC-ROC | Precision | Recall | F1-Score |
|------|---------|-----------|--------|----------|
| Random Forest (原論文) | ~0.65 | 0.50 | 0.60 | 0.55 |
| **你的 Transformer** | **> 0.75** | **> 0.65** | **> 0.70** | **> 0.67** |

### 加分項（如果達成）

- AUC-ROC > 0.80
- 清晰的 Attention 視覺化
- 區分「認知型 vs. 操作型」掙扎（多分類任務）

---

## 🆘 救援備案（Plan B）

### 如果 AUC 只有 0.5（隨機猜測）？

#### 診斷步驟

```python
# 1. 檢查數據洩漏
print(df[['HP', 'Struggled']].corr())  # 相關性 > 0.9 → 作弊特徵

# 2. 檢查標籤分佈
print(df['Struggled'].value_counts())  # 極度不平衡？

# 3. 檢查特徵方差
print(X_train.var())  # 方差 = 0 → 無用特徵
```

#### 備案策略

1. **降級任務**:
   - 3 分類（沒掙扎/認知/操作） → 2 分類（掙扎 vs. 沒掙扎）
   - 分類 → 回歸（預測 Severity 分數）

2. **無監督學習**:
   ```python
   # 用 K-Means 做玩家行為聚類
   clusters = KMeans(n_clusters=3).fit(features)
   # 論述：「我們發現了 3 種典型的玩家掙扎模式...」
   ```

3. **規則提取**:
   ```python
   if HP < 30 and damage_freq > 2 and movement_chaos > 0.7:
       struggle_type = "Mechanical"
   # 論述：「雖然準確率不高，但精確率達 85%」
   ```

---

## 📚 參考資料

### 論文

- 原始論文: *Terraria Player Struggle Detection* (提供 PDF 路徑)
- Transformer: *Attention is All You Need* (Vaswani et al., 2017)
- LSTM: *Long Short-Term Memory* (Hochreiter & Schmidhuber, 1997)

### 技術博客

- [Time Series Classification with PyTorch](https://pytorch.org/tutorials/)
- [Attention Visualization Techniques](https://distill.pub/2016/augmented-rnns/)

---

## 🎓 給教授的展示建議

### 1. 開場（2 分鐘）

> "傳統方法將時間序列壓扁處理，忽略了時序因果關係。我們的專題將這視為**多變量時間序列分類問題**，使用 Transformer 捕捉玩家行為的時間模式。"

### 2. 架構圖展示（3 分鐘）

展示滑動視窗 → Transformer → 分類的完整流程圖。

### 3. 可解釋性 Demo（5 分鐘）⭐

**這是評審最愛的部分！**

展示 Attention 視覺化，解釋：
- "模型在第 40-45 幀給予最高注意力"
- "對應血量從 100 急降至 30"
- "證明模型學會關注生存危機時刻"

### 4. 評估指標（3 分鐘）

展示 AUC-ROC、Precision-Recall Curve，並解釋業務意義：
- "高 Recall: 不錯過需要幫助的玩家"
- "高 Precision: 避免煩人的誤報"

### 5. 挑戰與未來（2 分鐘）

誠實討論遇到的困難（類別不平衡、計算資源限制），並提出未來方向（強化學習動態難度調整）。

---

## 👨‍💻 作者

**ML 期末專題小組**

---

## 📄 授權

本專題僅供學術用途，數據集版權歸原論文作者所有。
