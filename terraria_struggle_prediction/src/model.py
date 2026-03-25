"""
步驟 3: 時間序列 Transformer 模型架構
用於預測玩家掙扎狀態的輕量級 Transformer Encoder
"""

import torch
import torch.nn as nn
import math
from typing import Tuple, Optional


class PositionalEncoding(nn.Module):
    """
    位置編碼 (Positional Encoding)

    為時間序列添加位置資訊，讓 Transformer 能理解時間順序
    使用正弦/余弦函數生成固定的位置編碼

    公式:
        PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        """
        Args:
            d_model: 模型隱藏層維度
            max_len: 最大序列長度
            dropout: Dropout 比例
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 創建位置編碼矩陣 (max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )  # (d_model/2,)

        pe = torch.zeros(max_len, 1, d_model)  # (max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)  # 偶數維度用 sin
        pe[:, 0, 1::2] = torch.cos(position * div_term)  # 奇數維度用 cos

        self.register_buffer('pe', pe)  # 註冊為 buffer（不參與梯度更新）

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 輸入張量 (seq_len, batch_size, d_model)

        Returns:
            添加位置編碼後的張量 (seq_len, batch_size, d_model)
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


class TimeSeriesTransformer(nn.Module):
    """
    時間序列 Transformer 分類器

    架構:
        1. Feature Projection: 將輸入特徵映射到隱藏維度
        2. Positional Encoding: 添加時間位置資訊
        3. Transformer Encoder: 多層自注意力機制
        4. Aggregation: 取最後一個時間步的輸出
        5. Classification Head: 二元分類

    重要: 保存 attention weights 以便後續可解釋性分析
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.2,
        max_seq_len: int = 100
    ):
        """
        Args:
            input_dim: 輸入特徵維度
            hidden_dim: Transformer 隱藏層維度
            num_heads: Multi-Head Attention 頭數
            num_layers: Transformer Encoder 層數
            dropout: Dropout 比例
            max_seq_len: 最大序列長度
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers

        # ========== 1. Feature Projection Layer ==========
        # 將輸入特徵維度映射到 hidden_dim
        self.feature_projection = nn.Linear(input_dim, hidden_dim)

        # ========== 2. Positional Encoding ==========
        self.positional_encoding = PositionalEncoding(
            d_model=hidden_dim,
            max_len=max_seq_len,
            dropout=dropout
        )

        # ========== 3. Transformer Encoder Layers ==========
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,  # FFN 中間層通常是 4 倍
            dropout=dropout,
            activation='gelu',  # GELU 比 ReLU 更平滑
            batch_first=False  # 設為 False，輸入格式為 (seq_len, batch, features)
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # ========== 4. Classification Head ==========
        # 多層 MLP 分類頭
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)  # 二元分類輸出 logit
        )

        # ========== 5. 儲存 Attention Weights（用於可解釋性） ==========
        self.attention_weights = None

        print(f"[Model] TimeSeriesTransformer 初始化完成")
        print(f"  - Input Dim: {input_dim}")
        print(f"  - Hidden Dim: {hidden_dim}")
        print(f"  - Num Heads: {num_heads}")
        print(f"  - Num Layers: {num_layers}")
        print(f"  - Total Params: {self.count_parameters():,}")

    def count_parameters(self) -> int:
        """計算模型參數總數"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        前向傳播

        Args:
            x: 輸入張量 (batch_size, seq_len, input_dim)
            return_attention: 是否返回 attention weights（用於可解釋性）

        Returns:
            logits: 分類 logits (batch_size,)
            attention_weights: 注意力權重（如果 return_attention=True）
        """
        batch_size, seq_len, _ = x.shape

        # ========== 1. Feature Projection ==========
        x = self.feature_projection(x)  # (batch, seq_len, hidden_dim)

        # ========== 2. 轉換為 Transformer 所需格式 ==========
        # PyTorch Transformer 預期輸入: (seq_len, batch, features)
        x = x.permute(1, 0, 2)  # (seq_len, batch, hidden_dim)

        # ========== 3. Positional Encoding ==========
        x = self.positional_encoding(x)  # (seq_len, batch, hidden_dim)

        # ========== 4. Transformer Encoding ==========
        # 注意: 原生 TransformerEncoder 不直接返回 attention weights
        # 需要自定義實作來獲取（見下方的 forward_with_attention）
        if return_attention:
            encoded, attention_weights = self.forward_with_attention(x)
        else:
            encoded = self.transformer_encoder(x)  # (seq_len, batch, hidden_dim)
            attention_weights = None

        # ========== 5. 序列聚合 ==========
        # 方案 1: 取最後一個時間步（預測當前時刻）
        last_hidden = encoded[-1, :, :]  # (batch, hidden_dim)

        # 方案 2: 全局平均池化（可選）
        # pooled = encoded.mean(dim=0)  # (batch, hidden_dim)

        # ========== 6. 分類 ==========
        logits = self.classifier(last_hidden).squeeze(-1)  # (batch,)

        return logits, attention_weights

    def forward_with_attention(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        自定義前向傳播，返回 attention weights

        注意: 這裡使用一個技巧 - 通過 hook 來提取中間層的 attention weights

        Args:
            x: 輸入張量 (seq_len, batch, hidden_dim)

        Returns:
            encoded: 編碼後的張量 (seq_len, batch, hidden_dim)
            attention_weights: 注意力權重 (num_layers, batch, num_heads, seq_len, seq_len)
        """
        attention_list = []

        def hook_fn(module, input, output):
            # TransformerEncoderLayer 的輸出包含 attention weights
            # 但預設不返回，需要修改 forward 或使用 hook
            pass

        # 簡化實作：直接通過 Transformer Encoder
        # 完整的 attention 提取需要修改 TransformerEncoderLayer
        # 這裡先返回 None，在 interpretability.py 中用其他方法分析
        encoded = self.transformer_encoder(x)

        # TODO: 完整實作需要自定義 TransformerEncoderLayer
        # 目前先返回空的 attention weights
        attention_weights = None

        return encoded, attention_weights


class LSTMAttentionClassifier(nn.Module):
    """
    LSTM + Attention 分類器（備選方案）

    架構:
        1. LSTM Encoder
        2. Attention Mechanism（更容易提取 attention weights）
        3. Classification Head

    優點: Attention 權重更容易提取和視覺化
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # LSTM Encoder
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True  # 雙向 LSTM
        )

        # Attention Layer
        self.attention = nn.Linear(hidden_dim * 2, 1)  # *2 因為是雙向

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

        print(f"[Model] LSTM-Attention 初始化完成")
        print(f"  - Hidden Dim: {hidden_dim}")
        print(f"  - Num Layers: {num_layers}")
        print(f"  - Total Params: {self.count_parameters():,}")

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        """
        Args:
            x: (batch, seq_len, input_dim)

        Returns:
            logits: (batch,)
            attention_weights: (batch, seq_len) if return_attention=True
        """
        # LSTM Encoding
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_dim*2)

        # Attention Scores
        attention_scores = self.attention(lstm_out).squeeze(-1)  # (batch, seq_len)
        attention_weights = torch.softmax(attention_scores, dim=1)  # (batch, seq_len)

        # Weighted Sum
        context = torch.bmm(
            attention_weights.unsqueeze(1),  # (batch, 1, seq_len)
            lstm_out  # (batch, seq_len, hidden_dim*2)
        ).squeeze(1)  # (batch, hidden_dim*2)

        # Classification
        logits = self.classifier(context).squeeze(-1)  # (batch,)

        if return_attention:
            return logits, attention_weights
        else:
            return logits, None


if __name__ == "__main__":
    # ========== 測試模型 ==========
    print("="*60)
    print("測試 Transformer 模型")
    print("="*60)

    # 模擬數據
    batch_size = 16
    seq_len = 60
    input_dim = 12

    mock_input = torch.randn(batch_size, seq_len, input_dim)

    # 初始化模型
    model = TimeSeriesTransformer(
        input_dim=input_dim,
        hidden_dim=128,
        num_heads=4,
        num_layers=3,
        dropout=0.2
    )

    # 前向傳播
    logits, _ = model(mock_input)

    print(f"\n[測試結果]")
    print(f"  - Input shape: {mock_input.shape}")
    print(f"  - Output logits shape: {logits.shape}")
    print(f"  - Sample logits: {logits[:5]}")

    # 測試 LSTM 模型
    print(f"\n{'='*60}")
    print("測試 LSTM-Attention 模型")
    print("="*60)

    lstm_model = LSTMAttentionClassifier(
        input_dim=input_dim,
        hidden_dim=128,
        num_layers=2
    )

    logits, attention = lstm_model(mock_input, return_attention=True)

    print(f"\n[測試結果]")
    print(f"  - Output logits shape: {logits.shape}")
    print(f"  - Attention weights shape: {attention.shape}")
    print(f"  - Attention sum (should be 1): {attention[0].sum().item():.4f}")
