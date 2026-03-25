"""
步驟 4: 訓練與評估腳本
包含完整的訓練循環、評估指標計算、Early Stopping 等
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)
from typing import Dict, Tuple
import time
import os


class EarlyStopping:
    """Early Stopping 機制，防止過擬合"""

    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        """
        Args:
            patience: 容忍幾個 epoch 沒有改善
            min_delta: 最小改善幅度
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        """
        檢查是否應該 early stop

        Args:
            val_loss: 驗證集損失

        Returns:
            是否應該停止訓練
        """
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            print(f"  [Early Stopping] Counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0

        return self.early_stop


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device
) -> Tuple[float, float]:
    """
    訓練一個 epoch

    Args:
        model: 模型
        train_loader: 訓練集 DataLoader
        criterion: 損失函數
        optimizer: 優化器
        device: 設備

    Returns:
        avg_loss: 平均損失
        accuracy: 準確率
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (sequences, labels) in enumerate(train_loader):
        # 移動到設備
        sequences = sequences.to(device)  # (batch, seq_len, features)
        labels = labels.to(device)  # (batch,)

        # 前向傳播
        optimizer.zero_grad()
        logits, _ = model(sequences)  # (batch,)

        # 計算損失
        loss = criterion(logits, labels)

        # 反向傳播
        loss.backward()
        optimizer.step()

        # 統計
        total_loss += loss.item()
        predictions = (torch.sigmoid(logits) > 0.5).float()
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / len(train_loader)
    accuracy = correct / total

    return avg_loss, accuracy


def evaluate(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Dict[str, float]:
    """
    評估模型性能

    Args:
        model: 模型
        test_loader: 測試集 DataLoader
        criterion: 損失函數
        device: 設備

    Returns:
        metrics: 評估指標字典
    """
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():
        for sequences, labels in test_loader:
            sequences = sequences.to(device)
            labels = labels.to(device)

            # 前向傳播
            logits, _ = model(sequences)
            loss = criterion(logits, labels)

            # 計算機率
            probabilities = torch.sigmoid(logits)
            predictions = (probabilities > 0.5).float()

            # 收集結果
            total_loss += loss.item()
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

    # 轉換為 numpy
    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)

    # ========== 計算評估指標 ==========
    # 1. 損失與準確率
    avg_loss = total_loss / len(test_loader)
    accuracy = (all_predictions == all_labels).mean()

    # 2. AUC-ROC（最重要的指標）
    try:
        auc_roc = roc_auc_score(all_labels, all_probabilities)
    except:
        auc_roc = 0.5  # 如果只有一個類別，AUC 無法計算

    # 3. Precision, Recall, F1-Score
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        average='binary',
        zero_division=0
    )

    # 4. 混淆矩陣
    tn, fp, fn, tp = confusion_matrix(all_labels, all_predictions).ravel()

    metrics = {
        'loss': avg_loss,
        'accuracy': accuracy,
        'auc_roc': auc_roc,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'true_negatives': tn,
        'false_positives': fp,
        'false_negatives': fn,
        'true_positives': tp
    }

    return metrics, all_labels, all_predictions, all_probabilities


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    num_epochs: int,
    learning_rate: float,
    pos_weight: float,
    device: torch.device,
    checkpoint_dir: str = './checkpoints',
    early_stopping_patience: int = 10
) -> Dict:
    """
    完整的訓練流程

    Args:
        model: 模型
        train_loader: 訓練集 DataLoader
        test_loader: 測試集 DataLoader
        num_epochs: 訓練輪數
        learning_rate: 學習率
        pos_weight: 正樣本權重（處理類別不平衡）
        device: 設備
        checkpoint_dir: 模型保存路徑
        early_stopping_patience: Early Stopping 容忍度

    Returns:
        history: 訓練歷史記錄
    """
    print(f"\n{'='*70}")
    print(f"開始訓練")
    print(f"{'='*70}")

    # 創建 checkpoint 目錄
    os.makedirs(checkpoint_dir, exist_ok=True)

    # 移動模型到設備
    model = model.to(device)

    # ========== 損失函數（處理類別不平衡） ==========
    # pos_weight: 正樣本的權重，通常設為 (負樣本數 / 正樣本數)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight]).to(device)
    )

    # ========== 優化器 ==========
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # ========== Learning Rate Scheduler（可選） ==========
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        verbose=True
    )

    # ========== Early Stopping ==========
    early_stopping = EarlyStopping(patience=early_stopping_patience)

    # ========== 訓練歷史 ==========
    history = {
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_auc': [],
        'test_f1': []
    }

    best_auc = 0.0
    best_epoch = 0

    # ========== 訓練循環 ==========
    for epoch in range(num_epochs):
        start_time = time.time()

        # 訓練
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # 評估
        test_metrics, _, _, _ = evaluate(
            model, test_loader, criterion, device
        )

        # 更新學習率
        scheduler.step(test_metrics['loss'])

        # 記錄歷史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_metrics['loss'])
        history['test_auc'].append(test_metrics['auc_roc'])
        history['test_f1'].append(test_metrics['f1_score'])

        # 打印進度
        epoch_time = time.time() - start_time
        print(f"\nEpoch [{epoch+1}/{num_epochs}] ({epoch_time:.2f}s)")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Test Loss: {test_metrics['loss']:.4f} | Test AUC: {test_metrics['auc_roc']:.4f}")
        print(f"  Precision: {test_metrics['precision']:.4f} | Recall: {test_metrics['recall']:.4f} | F1: {test_metrics['f1_score']:.4f}")

        # 保存最佳模型
        if test_metrics['auc_roc'] > best_auc:
            best_auc = test_metrics['auc_roc']
            best_epoch = epoch + 1
            checkpoint_path = os.path.join(checkpoint_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'auc_roc': best_auc,
                'metrics': test_metrics
            }, checkpoint_path)
            print(f"  ✓ 保存最佳模型 (AUC: {best_auc:.4f})")

        # Early Stopping
        if early_stopping(test_metrics['loss']):
            print(f"\n[Early Stopping] 訓練在 Epoch {epoch+1} 提前結束")
            break

    print(f"\n{'='*70}")
    print(f"訓練完成!")
    print(f"  - 最佳 AUC: {best_auc:.4f} (Epoch {best_epoch})")
    print(f"  - 模型保存於: {checkpoint_path}")
    print(f"{'='*70}\n")

    return history


def print_evaluation_report(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray
):
    """
    打印完整的評估報告

    Args:
        labels: 真實標籤
        predictions: 預測標籤
        probabilities: 預測機率
    """
    print(f"\n{'='*70}")
    print(f"詳細評估報告")
    print(f"{'='*70}\n")

    # 1. 分類報告
    print("分類報告:")
    print(classification_report(
        labels,
        predictions,
        target_names=['No Struggle', 'Struggle'],
        digits=4
    ))

    # 2. 混淆矩陣
    cm = confusion_matrix(labels, predictions)
    print("\n混淆矩陣:")
    print(f"                預測")
    print(f"              0(正常)  1(掙扎)")
    print(f"實際 0(正常)    {cm[0,0]:6d}  {cm[0,1]:6d}")
    print(f"     1(掙扎)    {cm[1,0]:6d}  {cm[1,1]:6d}")

    # 3. AUC-ROC
    auc = roc_auc_score(labels, probabilities)
    print(f"\nAUC-ROC: {auc:.4f}")

    # 4. 業務解讀
    tn, fp, fn, tp = cm.ravel()
    print(f"\n業務解讀:")
    print(f"  - 正確識別掙扎: {tp} 次（召回率: {tp/(tp+fn):.2%}）")
    print(f"  - 誤報（煩人）: {fp} 次（誤報率: {fp/(fp+tn):.2%}）")
    print(f"  - 漏報（錯失幫助時機）: {fn} 次")

    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    # 測試訓練流程（使用模擬數據）
    from model import TimeSeriesTransformer

    print("測試訓練流程...")

    # 模擬數據
    from torch.utils.data import TensorDataset, DataLoader
    import numpy as np

    np.random.seed(42)
    torch.manual_seed(42)

    # 生成模擬序列數據
    num_train = 1000
    num_test = 200
    seq_len = 60
    num_features = 12

    train_sequences = torch.randn(num_train, seq_len, num_features)
    train_labels = torch.randint(0, 2, (num_train,)).float()

    test_sequences = torch.randn(num_test, seq_len, num_features)
    test_labels = torch.randint(0, 2, (num_test,)).float()

    train_dataset = TensorDataset(train_sequences, train_labels)
    test_dataset = TensorDataset(test_sequences, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # 初始化模型
    model = TimeSeriesTransformer(
        input_dim=num_features,
        hidden_dim=64,
        num_heads=4,
        num_layers=2
    )

    # 訓練（只跑 3 個 epoch 測試）
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用設備: {device}")

    history = train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        num_epochs=3,
        learning_rate=1e-3,
        pos_weight=1.0,
        device=device,
        early_stopping_patience=10
    )

    print("訓練流程測試完成!")
