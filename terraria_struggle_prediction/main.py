"""
主執行腳本 - Terraria 玩家掙扎預測專題
整合所有模組，完成從數據預處理到模型訓練、評估與可解釋性分析的完整流程
"""

import sys
sys.path.append('./src')

import torch
import numpy as np
import glob
import os
import argparse
from datetime import datetime

# 導入自定義模組
from preprocessing import TerrariaDataPreprocessor
from dataset import create_dataloaders
from model import TimeSeriesTransformer, LSTMAttentionClassifier
from train import train_model, evaluate, print_evaluation_report
from interpretability import analyze_single_prediction, AttentionVisualizer, FeatureImportanceAnalyzer, AttentionExtractor

# 導入配置
import config


def parse_args():
    """解析命令列參數"""
    parser = argparse.ArgumentParser(description='Terraria 玩家掙扎預測專題')

    parser.add_argument('--mode', type=str, default='train',
                       choices=['train', 'evaluate', 'interpret'],
                       help='執行模式: train(訓練) | evaluate(評估) | interpret(可解釋性分析)')

    parser.add_argument('--model_type', type=str, default='transformer',
                       choices=['transformer', 'lstm'],
                       help='模型類型: transformer | lstm')

    parser.add_argument('--data_dir', type=str, default='../Terraria Dataset',
                       help='數據集目錄')

    parser.add_argument('--quest', type=str, default='TrainingQ1',
                       choices=['TrainingQ1', 'TrainingQ2', 'TrainingQ3', 'all'],
                       help='使用哪個 Quest 的數據')

    parser.add_argument('--num_files', type=int, default=5,
                       help='使用多少個 CSV 文件（-1 表示全部）')

    parser.add_argument('--epochs', type=int, default=config.NUM_EPOCHS,
                       help='訓練輪數')

    parser.add_argument('--batch_size', type=int, default=config.BATCH_SIZE,
                       help='批次大小')

    parser.add_argument('--checkpoint', type=str, default=None,
                       help='載入模型 checkpoint 路徑（用於評估或繼續訓練）')

    parser.add_argument('--save_dir', type=str, default='./results',
                       help='結果保存目錄')

    return parser.parse_args()


def load_data(args):
    """
    載入並預處理數據

    Args:
        args: 命令列參數

    Returns:
        features: 特徵矩陣 (N, num_features)
        labels: 標籤向量 (N,)
        preprocessor: 預處理器實例
    """
    print(f"\n{'='*70}")
    print(f"步驟 1: 數據載入與預處理")
    print(f"{'='*70}\n")

    # 獲取 CSV 文件列表
    if args.quest == 'all':
        quest_dirs = config.QUEST_DIRS
    else:
        quest_dirs = [args.quest]

    csv_files = []
    for quest_dir in quest_dirs:
        quest_path = os.path.join(args.data_dir, quest_dir)
        files = glob.glob(os.path.join(quest_path, "*.csv"))
        csv_files.extend(files)

    # 限制文件數量
    if args.num_files > 0:
        csv_files = csv_files[:args.num_files]

    print(f"找到 {len(csv_files)} 個 CSV 文件:")
    for f in csv_files[:5]:
        print(f"  - {os.path.basename(f)}")
    if len(csv_files) > 5:
        print(f"  ... 還有 {len(csv_files)-5} 個文件")

    # 預處理數據
    preprocessor = TerrariaDataPreprocessor()
    features, labels = preprocessor.process_dataset(csv_files, fit=True)

    return features, labels, preprocessor


def train_pipeline(args, features, labels, preprocessor):
    """
    訓練流程

    Args:
        args: 命令列參數
        features: 特徵矩陣
        labels: 標籤向量
        preprocessor: 預處理器
    """
    print(f"\n{'='*70}")
    print(f"步驟 2: 創建 DataLoader")
    print(f"{'='*70}\n")

    # 創建 DataLoader
    train_loader, test_loader, stats = create_dataloaders(
        features=features,
        labels=labels,
        train_ratio=config.TRAIN_RATIO,
        sequence_length=config.SEQUENCE_LENGTH,
        step_size=config.STEP_SIZE,
        batch_size=args.batch_size,
        num_workers=0
    )

    print(f"\n{'='*70}")
    print(f"步驟 3: 初始化模型")
    print(f"{'='*70}\n")

    # 初始化模型
    if args.model_type == 'transformer':
        model = TimeSeriesTransformer(
            input_dim=stats['num_features'],
            hidden_dim=config.HIDDEN_DIM,
            num_heads=config.NUM_HEADS,
            num_layers=config.NUM_LAYERS,
            dropout=config.DROPOUT,
            max_seq_len=config.MAX_SEQ_LEN
        )
    else:  # LSTM
        model = LSTMAttentionClassifier(
            input_dim=stats['num_features'],
            hidden_dim=config.HIDDEN_DIM,
            num_layers=config.NUM_LAYERS,
            dropout=config.DROPOUT
        )

    # 訓練模型
    history = train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        num_epochs=args.epochs,
        learning_rate=config.LEARNING_RATE,
        pos_weight=stats['pos_weight'],
        device=config.DEVICE,
        checkpoint_dir=config.CHECKPOINT_DIR,
        early_stopping_patience=config.EARLY_STOPPING_PATIENCE
    )

    # 最終評估
    print(f"\n{'='*70}")
    print(f"步驟 4: 最終評估")
    print(f"{'='*70}\n")

    # 載入最佳模型
    best_model_path = os.path.join(config.CHECKPOINT_DIR, 'best_model.pth')
    checkpoint = torch.load(best_model_path, map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])

    # 評估
    criterion = torch.nn.BCEWithLogitsLoss()
    metrics, labels_np, predictions_np, probabilities_np = evaluate(
        model, test_loader, criterion, config.DEVICE
    )

    # 打印評估報告
    print_evaluation_report(labels_np, predictions_np, probabilities_np)

    # 保存結果
    save_results(args, history, metrics, preprocessor.feature_names)

    return model, test_loader, preprocessor


def evaluate_pipeline(args, features, labels, preprocessor):
    """
    評估流程（使用已訓練的模型）

    Args:
        args: 命令列參數
        features: 特徵矩陣
        labels: 標籤向量
        preprocessor: 預處理器
    """
    if args.checkpoint is None:
        print("[錯誤] 評估模式需要指定 --checkpoint 參數！")
        return

    print(f"\n載入模型: {args.checkpoint}")

    # 創建 DataLoader（僅測試集）
    _, test_loader, stats = create_dataloaders(
        features, labels,
        train_ratio=config.TRAIN_RATIO,
        sequence_length=config.SEQUENCE_LENGTH,
        step_size=config.STEP_SIZE,
        batch_size=args.batch_size
    )

    # 載入模型
    checkpoint = torch.load(args.checkpoint, map_location=config.DEVICE)

    if args.model_type == 'transformer':
        model = TimeSeriesTransformer(
            input_dim=stats['num_features'],
            hidden_dim=config.HIDDEN_DIM,
            num_heads=config.NUM_HEADS,
            num_layers=config.NUM_LAYERS
        )
    else:
        model = LSTMAttentionClassifier(
            input_dim=stats['num_features'],
            hidden_dim=config.HIDDEN_DIM,
            num_layers=config.NUM_LAYERS
        )

    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(config.DEVICE)

    # 評估
    criterion = torch.nn.BCEWithLogitsLoss()
    metrics, labels_np, predictions_np, probabilities_np = evaluate(
        model, test_loader, criterion, config.DEVICE
    )

    print_evaluation_report(labels_np, predictions_np, probabilities_np)


def interpret_pipeline(args, features, labels, preprocessor):
    """
    可解釋性分析流程

    Args:
        args: 命令列參數
        features: 特徵矩陣
        labels: 標籤向量
        preprocessor: 預處理器
    """
    if args.checkpoint is None:
        args.checkpoint = os.path.join(config.CHECKPOINT_DIR, 'best_model.pth')

    print(f"\n{'='*70}")
    print(f"可解釋性分析")
    print(f"{'='*70}\n")

    # 創建 DataLoader
    _, test_loader, stats = create_dataloaders(
        features, labels,
        train_ratio=config.TRAIN_RATIO,
        sequence_length=config.SEQUENCE_LENGTH,
        step_size=config.STEP_SIZE,
        batch_size=1  # 一次分析一個樣本
    )

    # 載入模型
    checkpoint = torch.load(args.checkpoint, map_location=config.DEVICE)

    if args.model_type == 'transformer':
        model = TimeSeriesTransformer(
            input_dim=stats['num_features'],
            hidden_dim=config.HIDDEN_DIM,
            num_heads=config.NUM_HEADS,
            num_layers=config.NUM_LAYERS
        )
    else:
        model = LSTMAttentionClassifier(
            input_dim=stats['num_features'],
            hidden_dim=config.HIDDEN_DIM
        )

    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(config.DEVICE)

    # 分析幾個樣本
    print(f"\n分析 {config.ATTENTION_VIS_SAMPLES} 個測試樣本...")

    for i, (sequences, label) in enumerate(test_loader):
        if i >= config.ATTENTION_VIS_SAMPLES:
            break

        sequence = sequences[0]  # (seq_len, features)
        label_int = int(label[0].item())

        save_dir = os.path.join(args.save_dir, f'sample_{i+1}')

        analyze_single_prediction(
            model=model,
            sequence=sequence,
            label=label_int,
            feature_names=preprocessor.feature_names,
            device=config.DEVICE,
            save_dir=save_dir
        )

    print(f"\n✓ 可解釋性分析完成！結果已保存至: {args.save_dir}")


def save_results(args, history, metrics, feature_names):
    """
    保存訓練結果

    Args:
        args: 命令列參數
        history: 訓練歷史
        metrics: 評估指標
        feature_names: 特徵名稱
    """
    import json

    # 創建結果目錄
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = os.path.join(args.save_dir, f"run_{timestamp}")
    os.makedirs(result_dir, exist_ok=True)

    # 保存配置
    config_dict = {
        'model_type': args.model_type,
        'sequence_length': config.SEQUENCE_LENGTH,
        'hidden_dim': config.HIDDEN_DIM,
        'num_heads': config.NUM_HEADS,
        'num_layers': config.NUM_LAYERS,
        'batch_size': args.batch_size,
        'learning_rate': config.LEARNING_RATE,
        'num_epochs': args.epochs
    }

    with open(os.path.join(result_dir, 'config.json'), 'w') as f:
        json.dump(config_dict, f, indent=2)

    # 保存指標
    with open(os.path.join(result_dir, 'metrics.json'), 'w') as f:
        # 將 numpy 類型轉為 Python 原生類型
        metrics_serializable = {k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                               for k, v in metrics.items()}
        json.dump(metrics_serializable, f, indent=2)

    print(f"\n✓ 結果已保存至: {result_dir}")


def main():
    """主函數"""
    args = parse_args()

    print(f"\n{'='*70}")
    print(f"Terraria 玩家掙扎預測專題")
    print(f"{'='*70}")
    print(f"模式: {args.mode}")
    print(f"模型: {args.model_type}")
    print(f"設備: {config.DEVICE}")
    print(f"{'='*70}\n")

    # 設置隨機種子
    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)

    # 載入數據
    features, labels, preprocessor = load_data(args)

    # 根據模式執行
    if args.mode == 'train':
        train_pipeline(args, features, labels, preprocessor)

    elif args.mode == 'evaluate':
        evaluate_pipeline(args, features, labels, preprocessor)

    elif args.mode == 'interpret':
        interpret_pipeline(args, features, labels, preprocessor)

    print(f"\n{'='*70}")
    print(f"執行完成!")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
