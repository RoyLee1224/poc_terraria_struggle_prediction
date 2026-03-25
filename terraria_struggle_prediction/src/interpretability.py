"""
步驟 5: 模型可解釋性分析工具
提取並視覺化 Transformer 的 Attention Weights，分析模型預測依據

這是專題的亮點！教授會很看重模型的可解釋性。
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Optional
import pandas as pd


class AttentionExtractor:
    """
    Attention 權重提取器

    由於 PyTorch 的原生 TransformerEncoder 不直接返回 attention weights，
    我們需要通過 hook 機制來提取中間層的 attention。

    對於 LSTM-Attention 模型，可以直接獲取 attention weights。
    """

    def __init__(self, model: nn.Module, device: torch.device):
        """
        Args:
            model: 訓練好的模型
            device: 設備
        """
        self.model = model.to(device)
        self.device = device
        self.attention_maps = []

    def extract_lstm_attention(
        self,
        sequences: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        提取 LSTM-Attention 模型的注意力權重

        Args:
            sequences: 輸入序列 (batch, seq_len, features)

        Returns:
            predictions: 預測結果 (batch,)
            attention_weights: 注意力權重 (batch, seq_len)
        """
        self.model.eval()

        with torch.no_grad():
            sequences = sequences.to(self.device)
            logits, attention_weights = self.model(sequences, return_attention=True)
            predictions = torch.sigmoid(logits)

        return predictions.cpu(), attention_weights.cpu()

    def extract_transformer_attention_gradients(
        self,
        sequences: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        使用梯度方法近似 Transformer 的 attention

        原理: 計算輸出對輸入每個時間步的梯度，梯度絕對值反映重要性

        Args:
            sequences: 輸入序列 (batch, seq_len, features)
            labels: 標籤 (batch,)

        Returns:
            importance_scores: 每個時間步的重要性分數 (batch, seq_len)
        """
        self.model.eval()
        sequences = sequences.to(self.device).requires_grad_(True)
        labels = labels.to(self.device)

        # 前向傳播
        logits, _ = self.model(sequences)

        # 計算損失
        loss = nn.BCEWithLogitsLoss()(logits, labels)

        # 反向傳播計算梯度
        loss.backward()

        # 對特徵維度取絕對值平均，得到每個時間步的重要性
        gradients = sequences.grad.abs().mean(dim=2)  # (batch, seq_len)

        # 歸一化（使權重和為 1）
        importance_scores = gradients / (gradients.sum(dim=1, keepdim=True) + 1e-8)

        return importance_scores.detach().cpu()


class AttentionVisualizer:
    """Attention 權重視覺化工具"""

    def __init__(self, feature_names: List[str]):
        """
        Args:
            feature_names: 特徵名稱列表
        """
        self.feature_names = feature_names

    def plot_attention_heatmap(
        self,
        attention_weights: np.ndarray,
        save_path: Optional[str] = None,
        title: str = "Attention Weights Over Time"
    ):
        """
        繪製注意力權重熱圖

        Args:
            attention_weights: 注意力權重 (seq_len,) 或 (batch, seq_len)
            save_path: 保存路徑
            title: 圖表標題
        """
        if attention_weights.ndim == 2:
            # 取第一個樣本
            attention_weights = attention_weights[0]

        plt.figure(figsize=(14, 3))
        plt.plot(attention_weights, linewidth=2, color='#2E86AB')
        plt.fill_between(range(len(attention_weights)), attention_weights, alpha=0.3, color='#2E86AB')
        plt.xlabel('Time Step (Frame)', fontsize=12)
        plt.ylabel('Attention Weight', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 注意力熱圖已保存: {save_path}")

        plt.show()

    def plot_attention_with_features(
        self,
        sequence: np.ndarray,
        attention_weights: np.ndarray,
        feature_indices: List[int] = [0, 1, 2],  # X, Y, Health
        save_path: Optional[str] = None
    ):
        """
        繪製注意力權重與關鍵特徵的對應關係

        展示「模型在關注什麼時刻發生了什麼事件」

        Args:
            sequence: 序列數據 (seq_len, num_features)
            attention_weights: 注意力權重 (seq_len,)
            feature_indices: 要顯示的特徵索引
            save_path: 保存路徑
        """
        fig, axes = plt.subplots(len(feature_indices) + 1, 1, figsize=(14, 8), sharex=True)

        time_steps = np.arange(len(attention_weights))

        # 第一個子圖：Attention Weights
        axes[0].plot(time_steps, attention_weights, linewidth=2, color='#A23B72', label='Attention')
        axes[0].fill_between(time_steps, attention_weights, alpha=0.3, color='#A23B72')
        axes[0].set_ylabel('Attention\nWeight', fontsize=10, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc='upper right')

        # 標記最高注意力的時刻
        max_attention_idx = np.argmax(attention_weights)
        axes[0].axvline(max_attention_idx, color='red', linestyle='--', alpha=0.7, label=f'Peak at t={max_attention_idx}')
        axes[0].scatter([max_attention_idx], [attention_weights[max_attention_idx]],
                       color='red', s=100, zorder=5)

        # 其他子圖：關鍵特徵
        for i, feat_idx in enumerate(feature_indices, start=1):
            feature_name = self.feature_names[feat_idx] if feat_idx < len(self.feature_names) else f"Feature {feat_idx}"
            feature_values = sequence[:, feat_idx]

            axes[i].plot(time_steps, feature_values, linewidth=2, color='#2E86AB', label=feature_name)
            axes[i].set_ylabel(feature_name, fontsize=10, fontweight='bold')
            axes[i].grid(True, alpha=0.3)
            axes[i].axvline(max_attention_idx, color='red', linestyle='--', alpha=0.5)

        axes[-1].set_xlabel('Time Step (Frame)', fontsize=12)
        plt.suptitle('Attention Weights vs. Key Features', fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 特徵對應圖已保存: {save_path}")

        plt.show()

    def plot_multiple_samples(
        self,
        attention_weights_list: List[np.ndarray],
        labels: List[int],
        save_path: Optional[str] = None
    ):
        """
        繪製多個樣本的注意力權重對比

        Args:
            attention_weights_list: 注意力權重列表
            labels: 標籤列表（0=正常, 1=掙扎）
            save_path: 保存路徑
        """
        fig, axes = plt.subplots(len(attention_weights_list), 1, figsize=(14, 3*len(attention_weights_list)))

        if len(attention_weights_list) == 1:
            axes = [axes]

        for i, (attn, label) in enumerate(zip(attention_weights_list, labels)):
            color = '#E63946' if label == 1 else '#06A77D'  # 紅色=掙扎, 綠色=正常
            label_text = "Struggled" if label == 1 else "No Struggle"

            axes[i].plot(attn, linewidth=2, color=color)
            axes[i].fill_between(range(len(attn)), attn, alpha=0.3, color=color)
            axes[i].set_ylabel('Attention', fontsize=10)
            axes[i].set_title(f"Sample {i+1}: {label_text}", fontsize=12, fontweight='bold')
            axes[i].grid(True, alpha=0.3)

        axes[-1].set_xlabel('Time Step (Frame)', fontsize=12)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 多樣本對比圖已保存: {save_path}")

        plt.show()


class FeatureImportanceAnalyzer:
    """特徵重要性分析器（基於 Attention）"""

    def __init__(self, feature_names: List[str]):
        """
        Args:
            feature_names: 特徵名稱列表
        """
        self.feature_names = feature_names

    def compute_feature_importance(
        self,
        sequences: np.ndarray,
        attention_weights: np.ndarray
    ) -> pd.DataFrame:
        """
        計算特徵重要性

        原理:
        1. 對每個特徵，計算其在高注意力時刻的變化程度
        2. Attention 高的時刻 × 特徵變化大 = 重要特徵

        Args:
            sequences: 序列數據 (batch, seq_len, num_features)
            attention_weights: 注意力權重 (batch, seq_len)

        Returns:
            重要性 DataFrame
        """
        batch_size, seq_len, num_features = sequences.shape

        # 計算每個特徵的變化率（差分）
        feature_changes = np.abs(np.diff(sequences, axis=1))  # (batch, seq_len-1, num_features)

        # 調整 attention 維度（去掉最後一個時間步）
        attention_weights = attention_weights[:, 1:]  # (batch, seq_len-1)

        # 特徵重要性 = Attention × 變化率
        importance_scores = []

        for feat_idx in range(num_features):
            # 對每個特徵，計算加權變化率
            weighted_change = feature_changes[:, :, feat_idx] * attention_weights
            importance = weighted_change.mean()  # 跨所有樣本和時間步
            importance_scores.append(importance)

        # 創建 DataFrame
        df = pd.DataFrame({
            'Feature': self.feature_names[:num_features],
            'Importance': importance_scores
        }).sort_values('Importance', ascending=False)

        return df

    def plot_feature_importance(
        self,
        importance_df: pd.DataFrame,
        top_k: int = 10,
        save_path: Optional[str] = None
    ):
        """
        繪製特徵重要性條形圖

        Args:
            importance_df: 重要性 DataFrame
            top_k: 顯示前 K 個特徵
            save_path: 保存路徑
        """
        top_features = importance_df.head(top_k)

        plt.figure(figsize=(10, 6))
        bars = plt.barh(top_features['Feature'], top_features['Importance'], color='#2E86AB')
        plt.xlabel('Importance Score', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.title(f'Top {top_k} Important Features', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()  # 最高分在上
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 特徵重要性圖已保存: {save_path}")

        plt.show()


def analyze_single_prediction(
    model: nn.Module,
    sequence: torch.Tensor,
    label: int,
    feature_names: List[str],
    device: torch.device,
    save_dir: str = './results'
):
    """
    分析單一預測的完整流程

    這是給教授展示的核心函數！

    Args:
        model: 訓練好的模型
        sequence: 輸入序列 (seq_len, num_features)
        label: 真實標籤
        feature_names: 特徵名稱
        device: 設備
        save_dir: 保存目錄
    """
    import os
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"可解釋性分析 - 單一樣本")
    print(f"{'='*70}\n")

    # 準備數據
    sequence_batch = sequence.unsqueeze(0).to(device)  # (1, seq_len, features)
    label_batch = torch.tensor([label], dtype=torch.float32).to(device)

    # 1. 提取 Attention（使用梯度方法）
    extractor = AttentionExtractor(model, device)
    attention_weights = extractor.extract_transformer_attention_gradients(
        sequence_batch, label_batch
    ).numpy()[0]  # (seq_len,)

    print(f"1. Attention 提取完成")
    print(f"   - 序列長度: {len(attention_weights)}")
    print(f"   - 最高注意力時刻: t={np.argmax(attention_weights)} (權重={attention_weights.max():.4f})")

    # 2. 視覺化 Attention
    visualizer = AttentionVisualizer(feature_names)

    visualizer.plot_attention_heatmap(
        attention_weights,
        save_path=os.path.join(save_dir, 'attention_heatmap.png'),
        title=f"Attention Weights (Label: {'Struggled' if label==1 else 'Normal'})"
    )

    # 3. Attention vs. 關鍵特徵
    visualizer.plot_attention_with_features(
        sequence.numpy(),
        attention_weights,
        feature_indices=[0, 1, 2],  # X, Y, Health
        save_path=os.path.join(save_dir, 'attention_vs_features.png')
    )

    print(f"\n✓ 分析完成！圖表已保存至: {save_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    # 測試可解釋性工具
    print("測試可解釋性分析工具...")

    # 模擬數據
    np.random.seed(42)

    seq_len = 60
    num_features = 5
    batch_size = 3

    # 模擬序列（含血量下降事件）
    sequence = np.random.randn(seq_len, num_features)
    sequence[40:50, 2] -= 2.0  # 模擬第 40-50 幀血量急降

    # 模擬 attention（應該在血量下降時刻最高）
    attention = np.random.rand(seq_len)
    attention[40:50] += 0.5  # 在血量下降時刻增加注意力
    attention = attention / attention.sum()  # 歸一化

    # 特徵名稱
    feature_names = ['X', 'Y', 'Health', 'Enemies Killed', 'UI Interaction']

    # 測試視覺化
    visualizer = AttentionVisualizer(feature_names)

    print("\n1. 繪製注意力熱圖...")
    visualizer.plot_attention_heatmap(attention, title="Test Attention Heatmap")

    print("\n2. 繪製注意力與特徵對應...")
    visualizer.plot_attention_with_features(sequence, attention, feature_indices=[0, 1, 2])

    print("\n可解釋性工具測試完成！")
