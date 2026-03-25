"""
步驟 2: PyTorch Dataset 與滑動視窗
將 2D 特徵矩陣轉換為 3D 時間序列張量，並建立 DataLoader
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple, List


class SlidingWindowDataset(Dataset):
    """
    滑動視窗時間序列數據集

    將原始 2D 特徵矩陣 (N, Features) 轉換為 3D 張量 (Samples, Sequence_Length, Features)

    重要概念:
    - Sequence_Length: 每個樣本包含的時間步數（如 60 幀 = 1 秒）
    - Step_Size: 滑動窗口的步長（如 30 表示 50% 重疊）
    - Label: 取窗口「最後一幀」的標籤（預測當前時刻的掙扎狀態）
    """

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        sequence_length: int = 60,
        step_size: int = 30
    ):
        """
        Args:
            features: 原始特徵矩陣 (N, num_features)
            labels: 原始標籤向量 (N,)
            sequence_length: 時間序列長度
            step_size: 滑動窗口步長
        """
        self.features = features
        self.labels = labels
        self.sequence_length = sequence_length
        self.step_size = step_size

        # 生成所有有效的窗口索引
        self.indices = self._generate_window_indices()

        print(f"[Dataset] 滑動視窗設定:")
        print(f"  - 原始樣本數: {len(features)}")
        print(f"  - 序列長度: {sequence_length}")
        print(f"  - 步長: {step_size}")
        print(f"  - 生成窗口數: {len(self.indices)}")

    def _generate_window_indices(self) -> List[int]:
        """
        生成所有有效的滑動窗口起始索引

        Returns:
            窗口起始索引列表
        """
        indices = []
        max_start_idx = len(self.features) - self.sequence_length

        for start_idx in range(0, max_start_idx + 1, self.step_size):
            indices.append(start_idx)

        return indices

    def __len__(self) -> int:
        """返回數據集大小（窗口數量）"""
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        獲取單一樣本

        Args:
            idx: 樣本索引

        Returns:
            sequence: 時間序列特徵 (sequence_length, num_features)
            label: 標籤（最後一幀的掙扎狀態） (scalar)
        """
        # 獲取窗口起始索引
        start_idx = self.indices[idx]
        end_idx = start_idx + self.sequence_length

        # 提取序列
        sequence = self.features[start_idx:end_idx]

        # 標籤取最後一幀（預測當前時刻）
        label = self.labels[end_idx - 1]

        # 轉換為 PyTorch 張量
        sequence_tensor = torch.tensor(sequence, dtype=torch.float32)
        label_tensor = torch.tensor(label, dtype=torch.float32)

        return sequence_tensor, label_tensor


def create_dataloaders(
    features: np.ndarray,
    labels: np.ndarray,
    train_ratio: float = 0.8,
    sequence_length: int = 60,
    step_size: int = 30,
    batch_size: int = 32,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, dict]:
    """
    創建訓練與測試 DataLoader

    重要: 按「時間順序」切分，避免 Data Leakage!

    Args:
        features: 特徵矩陣 (N, num_features)
        labels: 標籤向量 (N,)
        train_ratio: 訓練集比例
        sequence_length: 時間序列長度
        step_size: 滑動窗口步長
        batch_size: 批次大小
        num_workers: DataLoader 工作線程數

    Returns:
        train_loader: 訓練集 DataLoader
        test_loader: 測試集 DataLoader
        stats: 數據集統計資訊
    """
    print(f"\n[DataLoader] 創建訓練/測試集...")

    # ========== 按時間順序切分 ==========
    split_idx = int(len(features) * train_ratio)

    train_features = features[:split_idx]
    train_labels = labels[:split_idx]

    test_features = features[split_idx:]
    test_labels = labels[split_idx:]

    print(f"  - 訓練集: {len(train_features)} 幀")
    print(f"  - 測試集: {len(test_features)} 幀")

    # ========== 創建 Dataset ==========
    train_dataset = SlidingWindowDataset(
        train_features, train_labels, sequence_length, step_size
    )

    test_dataset = SlidingWindowDataset(
        test_features, test_labels, sequence_length, step_size
    )

    # ========== 計算類別權重（用於處理不平衡問題） ==========
    num_positive = train_labels.sum()
    num_negative = len(train_labels) - num_positive
    pos_weight = num_negative / max(num_positive, 1)  # 避免除以零

    print(f"\n[類別統計]")
    print(f"  - 訓練集掙扎樣本: {num_positive} ({num_positive/len(train_labels):.2%})")
    print(f"  - 建議 pos_weight: {pos_weight:.2f}")

    # ========== 創建 DataLoader ==========
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,  # 訓練時打亂（在窗口層級打亂，不是時間步）
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # 測試時不打亂
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    stats = {
        'train_samples': len(train_dataset),
        'test_samples': len(test_dataset),
        'pos_weight': pos_weight,
        'num_features': features.shape[1],
        'sequence_length': sequence_length
    }

    print(f"\n[DataLoader 完成]")
    print(f"  - 訓練批次數: {len(train_loader)}")
    print(f"  - 測試批次數: {len(test_loader)}")

    return train_loader, test_loader, stats


if __name__ == "__main__":
    # ========== 測試 Dataset ==========
    print("="*60)
    print("測試滑動視窗 Dataset")
    print("="*60)

    # 生成模擬數據
    np.random.seed(42)
    num_frames = 1000
    num_features = 10

    mock_features = np.random.randn(num_frames, num_features)
    mock_labels = np.random.randint(0, 2, num_frames)

    # 創建 DataLoader
    train_loader, test_loader, stats = create_dataloaders(
        mock_features,
        mock_labels,
        train_ratio=0.8,
        sequence_length=60,
        step_size=30,
        batch_size=16
    )

    # 測試一個批次
    print(f"\n[測試批次]")
    for batch_sequences, batch_labels in train_loader:
        print(f"  - Batch sequences shape: {batch_sequences.shape}")  # (batch_size, seq_len, features)
        print(f"  - Batch labels shape: {batch_labels.shape}")  # (batch_size,)
        print(f"  - 標籤分佈: {batch_labels.sum().item()}/{len(batch_labels)} 掙扎樣本")
        break

    print(f"\n[統計資訊]")
    for key, value in stats.items():
        print(f"  - {key}: {value}")
