"""
模組測試腳本
快速驗證所有自定義模組是否正常工作
"""

import sys
sys.path.append('./src')

import torch
import numpy as np


def test_preprocessing():
    """測試預處理模組"""
    print("\n" + "="*70)
    print("測試 1: 數據預處理模組")
    print("="*70)

    from preprocessing import TerrariaDataPreprocessor

    preprocessor = TerrariaDataPreprocessor()

    # 測試解析函數
    assert preprocessor.parse_health("100 / 100") == 100.0
    assert preprocessor.parse_health("50 / 100") == 50.0
    assert preprocessor.parse_enemies_killed("5 / 10") == 5

    print("✓ 預處理模組測試通過！")
    return True


def test_dataset():
    """測試 Dataset 模組"""
    print("\n" + "="*70)
    print("測試 2: PyTorch Dataset 模組")
    print("="*70)

    from dataset import SlidingWindowDataset, create_dataloaders

    # 模擬數據
    np.random.seed(42)
    features = np.random.randn(1000, 10)
    labels = np.random.randint(0, 2, 1000)

    # 測試 Dataset
    dataset = SlidingWindowDataset(features, labels, sequence_length=60, step_size=30)
    assert len(dataset) > 0

    # 測試 DataLoader
    train_loader, test_loader, stats = create_dataloaders(
        features, labels,
        train_ratio=0.8,
        sequence_length=60,
        step_size=30,
        batch_size=16
    )

    # 測試一個批次
    for sequences, batch_labels in train_loader:
        assert sequences.shape[1] == 60  # seq_len
        assert sequences.shape[2] == 10  # features
        break

    print("✓ Dataset 模組測試通過！")
    return True


def test_model():
    """測試模型模組"""
    print("\n" + "="*70)
    print("測試 3: 模型架構")
    print("="*70)

    from model import TimeSeriesTransformer, LSTMAttentionClassifier

    # 測試 Transformer
    model_transformer = TimeSeriesTransformer(
        input_dim=10,
        hidden_dim=64,
        num_heads=4,
        num_layers=2
    )

    # 模擬輸入
    x = torch.randn(8, 60, 10)  # (batch, seq_len, features)
    logits, _ = model_transformer(x)
    assert logits.shape == (8,)  # (batch,)

    print("✓ Transformer 模型測試通過！")

    # 測試 LSTM
    model_lstm = LSTMAttentionClassifier(
        input_dim=10,
        hidden_dim=64,
        num_layers=2
    )

    logits, attention = model_lstm(x, return_attention=True)
    assert logits.shape == (8,)
    assert attention.shape == (8, 60)

    print("✓ LSTM-Attention 模型測試通過！")
    return True


def test_train():
    """測試訓練模組"""
    print("\n" + "="*70)
    print("測試 4: 訓練與評估模組")
    print("="*70)

    from model import TimeSeriesTransformer
    from train import train_epoch, evaluate
    from torch.utils.data import TensorDataset, DataLoader
    import torch.nn as nn
    import torch.optim as optim

    # 模擬數據
    torch.manual_seed(42)
    train_sequences = torch.randn(100, 60, 10)
    train_labels = torch.randint(0, 2, (100,)).float()

    train_dataset = TensorDataset(train_sequences, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

    # 初始化模型
    model = TimeSeriesTransformer(input_dim=10, hidden_dim=32, num_heads=2, num_layers=1)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    device = torch.device('cpu')

    # 測試訓練一個 epoch
    loss, acc = train_epoch(model, train_loader, criterion, optimizer, device)
    assert loss > 0
    assert 0 <= acc <= 1

    print("✓ 訓練模組測試通過！")
    return True


def test_interpretability():
    """測試可解釋性模組"""
    print("\n" + "="*70)
    print("測試 5: 可解釋性分析模組")
    print("="*70)

    from interpretability import AttentionVisualizer, FeatureImportanceAnalyzer
    import matplotlib
    matplotlib.use('Agg')  # 非交互模式

    # 模擬數據
    np.random.seed(42)
    attention_weights = np.random.rand(60)
    attention_weights = attention_weights / attention_weights.sum()

    sequence = np.random.randn(60, 5)
    feature_names = ['X', 'Y', 'Health', 'Kills', 'UI']

    # 測試視覺化器
    visualizer = AttentionVisualizer(feature_names)

    # 測試特徵重要性分析器
    analyzer = FeatureImportanceAnalyzer(feature_names)

    sequences = np.random.randn(10, 60, 5)
    attentions = np.random.rand(10, 60)
    attentions = attentions / attentions.sum(axis=1, keepdims=True)

    importance_df = analyzer.compute_feature_importance(sequences, attentions)
    assert len(importance_df) == 5
    assert 'Feature' in importance_df.columns
    assert 'Importance' in importance_df.columns

    print("✓ 可解釋性模組測試通過！")
    return True


def main():
    """主測試函數"""
    print("\n" + "="*70)
    print("Terraria 專題 - 模組測試")
    print("="*70)

    results = []

    try:
        results.append(("預處理模組", test_preprocessing()))
    except Exception as e:
        print(f"❌ 預處理模組測試失敗: {e}")
        results.append(("預處理模組", False))

    try:
        results.append(("Dataset 模組", test_dataset()))
    except Exception as e:
        print(f"❌ Dataset 模組測試失敗: {e}")
        results.append(("Dataset 模組", False))

    try:
        results.append(("模型模組", test_model()))
    except Exception as e:
        print(f"❌ 模型模組測試失敗: {e}")
        results.append(("模型模組", False))

    try:
        results.append(("訓練模組", test_train()))
    except Exception as e:
        print(f"❌ 訓練模組測試失敗: {e}")
        results.append(("訓練模組", False))

    try:
        results.append(("可解釋性模組", test_interpretability()))
    except Exception as e:
        print(f"❌ 可解釋性模組測試失敗: {e}")
        results.append(("可解釋性模組", False))

    # 總結
    print("\n" + "="*70)
    print("測試總結")
    print("="*70)

    for name, passed in results:
        status = "✓ 通過" if passed else "❌ 失敗"
        print(f"{name:20s} {status}")

    all_passed = all(r[1] for r in results)

    if all_passed:
        print("\n🎉 所有測試通過！專題代碼可以正常運行。")
    else:
        print("\n⚠️ 部分測試失敗，請檢查錯誤訊息。")

    print("="*70 + "\n")

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
