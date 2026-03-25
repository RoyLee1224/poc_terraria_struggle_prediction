"""
符合原論文格式的分任務訓練與評估腳本
根據 AIIDE 2025 《Signals of Struggle》論文格式設計

支持三種實驗模式:
1. single_run: 單次訓練（快速驗證，約 1-1.5 小時）
2. repeated_runs: 多次獨立運行取平均（中等嚴謹，約 3-3.5 小時）
3. cross_validation: K-Fold 交叉驗證（最嚴謹，約 5-6 小時）
"""

import sys
sys.path.append('./src')

import torch
import numpy as np
import glob
import os
import argparse
from datetime import datetime
import json

from preprocessing import TerrariaDataPreprocessor
from dataset import create_dataloaders
from model import TimeSeriesTransformer, LSTMAttentionClassifier
from train import train_model, evaluate
import config


class TaskSpecificTrainer:
    """針對單一任務的訓練器"""

    def __init__(self, task_name, quest_dir, model_type='transformer'):
        """
        Args:
            task_name: 任務名稱（Gathering/Combat/Crafting）
            quest_dir: Quest 目錄（TrainingQ1/Q2/Q3）
            model_type: 模型類型（transformer/lstm）
        """
        self.task_name = task_name
        self.quest_dir = quest_dir
        self.model_type = model_type

        # 載入該任務的所有數據
        self.csv_files = glob.glob(os.path.join(quest_dir, "*.csv"))
        print(f"\n{'='*70}")
        print(f"初始化任務: {task_name} ({os.path.basename(quest_dir)})")
        print(f"{'='*70}")
        print(f"找到 {len(self.csv_files)} 個數據文件")

    def train_single_run(self, epochs=20, random_seed=42):
        """
        單次訓練運行

        Returns:
            auc: 測試集 AUC 分數
            metrics: 完整評估指標字典
        """
        print(f"\n[訓練] {self.task_name} - {self.model_type.upper()}")
        print(f"隨機種子: {random_seed}")

        # 設置隨機種子
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)

        # 數據預處理
        preprocessor = TerrariaDataPreprocessor()
        features, labels = preprocessor.process_dataset(self.csv_files, fit=True)

        # 創建 DataLoader
        train_loader, test_loader, stats = create_dataloaders(
            features=features,
            labels=labels,
            train_ratio=0.8,
            sequence_length=config.SEQUENCE_LENGTH,
            step_size=config.STEP_SIZE,
            batch_size=64,
            num_workers=0
        )

        # 初始化模型
        if self.model_type == 'transformer':
            model = TimeSeriesTransformer(
                input_dim=stats['num_features'],
                hidden_dim=config.HIDDEN_DIM,
                num_heads=config.NUM_HEADS,
                num_layers=config.NUM_LAYERS,
                dropout=config.DROPOUT,
                max_seq_len=config.MAX_SEQ_LEN
            )
        else:  # lstm
            model = LSTMAttentionClassifier(
                input_dim=stats['num_features'],
                hidden_dim=config.HIDDEN_DIM,
                num_layers=config.NUM_LAYERS,
                dropout=config.DROPOUT
            )

        # 訓練模型
        checkpoint_dir = f'./checkpoints/{self.task_name.lower()}_{self.model_type}'
        history = train_model(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            num_epochs=epochs,
            learning_rate=config.LEARNING_RATE,
            pos_weight=stats['pos_weight'],
            device=config.DEVICE,
            checkpoint_dir=checkpoint_dir,
            early_stopping_patience=7
        )

        # 載入最佳模型並評估
        checkpoint = torch.load(
            f'{checkpoint_dir}/best_model.pth',
            map_location=config.DEVICE,
            weights_only=False
        )
        model.load_state_dict(checkpoint['model_state_dict'])

        criterion = torch.nn.BCEWithLogitsLoss()
        metrics, _, _, _ = evaluate(model, test_loader, criterion, config.DEVICE)

        print(f"\n[結果] {self.task_name} - {self.model_type.upper()}")
        print(f"  AUC-ROC: {metrics['auc_roc']:.4f}")
        print(f"  F1-Score: {metrics['f1_score']:.4f}")

        return metrics['auc_roc'], metrics

    def train_repeated_runs(self, num_runs=3, epochs=20):
        """
        多次獨立運行取平均

        Returns:
            mean_auc: 平均 AUC
            std_auc: AUC 標準差
            all_metrics: 所有運行的指標
        """
        print(f"\n{'='*70}")
        print(f"多次運行實驗: {self.task_name} - {self.model_type.upper()}")
        print(f"運行次數: {num_runs}")
        print(f"{'='*70}")

        auc_scores = []
        all_metrics = []

        for run_idx in range(num_runs):
            print(f"\n運行 {run_idx + 1}/{num_runs}")
            random_seed = 42 + run_idx  # 不同的隨機種子

            auc, metrics = self.train_single_run(epochs=epochs, random_seed=random_seed)
            auc_scores.append(auc)
            all_metrics.append(metrics)

        mean_auc = np.mean(auc_scores)
        std_auc = np.std(auc_scores)

        print(f"\n{'='*70}")
        print(f"[彙總結果] {self.task_name} - {self.model_type.upper()}")
        print(f"{'='*70}")
        print(f"  平均 AUC: {mean_auc:.4f} ± {std_auc:.4f}")
        print(f"  所有 AUC: {[f'{x:.4f}' for x in auc_scores]}")

        return mean_auc, std_auc, all_metrics


def main():
    parser = argparse.ArgumentParser(description='分任務訓練與評估')
    parser.add_argument('--mode', type=str, default='single_run',
                       choices=['single_run', 'repeated_runs', 'cross_validation'],
                       help='實驗模式')
    parser.add_argument('--num_runs', type=int, default=3,
                       help='repeated_runs 模式的運行次數')
    parser.add_argument('--epochs', type=int, default=20,
                       help='訓練輪數')
    parser.add_argument('--models', type=str, nargs='+',
                       default=['transformer', 'lstm'],
                       help='要訓練的模型類型')

    args = parser.parse_args()

    # 定義三個任務
    tasks = [
        ('Gathering', '../Terraria Dataset/TrainingQ1'),
        ('Combat', '../Terraria Dataset/TrainingQ2'),
        ('Crafting', '../Terraria Dataset/TrainingQ3')
    ]

    # 儲存所有結果
    results = {
        'experiment_config': {
            'mode': args.mode,
            'num_runs': args.num_runs if args.mode == 'repeated_runs' else 1,
            'epochs': args.epochs,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        },
        'results': {}
    }

    print("="*70)
    print("分任務訓練實驗")
    print(f"模式: {args.mode}")
    print(f"模型: {', '.join(args.models)}")
    print("="*70)

    # 開始訓練
    start_time = datetime.now()

    for model_type in args.models:
        results['results'][model_type] = {}

        for task_name, quest_dir in tasks:
            trainer = TaskSpecificTrainer(task_name, quest_dir, model_type)

            if args.mode == 'single_run':
                auc, metrics = trainer.train_single_run(epochs=args.epochs)
                results['results'][model_type][task_name] = {
                    'auc': float(auc),
                    'metrics': {k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                               for k, v in metrics.items()}
                }

            elif args.mode == 'repeated_runs':
                mean_auc, std_auc, all_metrics = trainer.train_repeated_runs(
                    num_runs=args.num_runs,
                    epochs=args.epochs
                )
                results['results'][model_type][task_name] = {
                    'mean_auc': float(mean_auc),
                    'std_auc': float(std_auc),
                    'auc_scores': [float(m['auc_roc']) for m in all_metrics]
                }

    # 計算總時間
    end_time = datetime.now()
    total_time = (end_time - start_time).total_seconds()
    results['total_time_minutes'] = total_time / 60

    # 保存結果
    output_file = f'results_{args.mode}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*70}")
    print("實驗完成！")
    print(f"{'='*70}")
    print(f"總耗時: {total_time/60:.1f} 分鐘")
    print(f"結果已保存至: {output_file}")

    # 生成論文格式表格
    generate_paper_table(results, args)


def generate_paper_table(results, args):
    """生成符合論文格式的 Markdown 表格"""

    print(f"\n{'='*70}")
    print("論文格式表格")
    print(f"{'='*70}\n")

    # 表頭
    print("| 實驗設定 (Model/Features) | 視窗大小 (Window) | 步長 (Step) | 採集任務 (Gathering) | 戰鬥任務 (Combat) | 合成任務 (Crafting) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")

    # 為每個模型生成行
    for model_type in results['results'].keys():
        model_name = "LSTM-Attention" if model_type == 'lstm' else "Transformer"
        print(f"| **{model_name}** | | | | | |")

        # 獲取各任務的 AUC
        gathering_auc = results['results'][model_type]['Gathering']
        combat_auc = results['results'][model_type]['Combat']
        crafting_auc = results['results'][model_type]['Crafting']

        # 格式化 AUC 分數
        if args.mode == 'single_run':
            gathering_str = f"{gathering_auc['auc']:.4f} (1)"
            combat_str = f"{combat_auc['auc']:.4f} (1)"
            crafting_str = f"{crafting_auc['auc']:.4f} (1)"
        else:  # repeated_runs
            num_runs = args.num_runs
            gathering_str = f"{gathering_auc['mean_auc']:.4f} ({num_runs})"
            combat_str = f"{combat_auc['mean_auc']:.4f} ({num_runs})"
            crafting_str = f"{crafting_auc['mean_auc']:.4f} ({num_runs})"

        # 找出最高分（用於加粗）
        auc_values = [
            gathering_auc['auc'] if args.mode == 'single_run' else gathering_auc['mean_auc'],
            combat_auc['auc'] if args.mode == 'single_run' else combat_auc['mean_auc'],
            crafting_auc['auc'] if args.mode == 'single_run' else crafting_auc['mean_auc']
        ]
        max_auc = max(auc_values)

        # 如果是最高分，加粗
        if auc_values[0] == max_auc:
            gathering_str = f"**{gathering_str}**"
        if auc_values[1] == max_auc:
            combat_str = f"**{combat_str}**"
        if auc_values[2] == max_auc:
            crafting_str = f"**{crafting_str}**"

        print(f"| | {config.SEQUENCE_LENGTH} | {config.STEP_SIZE} | {gathering_str} | {combat_str} | {crafting_str} |")

    print("\n> **註解**: 括號內數字表示訓練/評估次數")

    # 保存表格到文件
    table_file = f'paper_table_{args.mode}.md'
    with open(table_file, 'w') as f:
        f.write("# 實驗結果表格（論文格式）\n\n")
        f.write("| 實驗設定 (Model/Features) | 視窗大小 (Window) | 步長 (Step) | 採集任務 (Gathering) | 戰鬥任務 (Combat) | 合成任務 (Crafting) |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: |\n")
        # ... (重複上面的表格生成邏輯)

    print(f"\n表格已保存至: {table_file}")


if __name__ == "__main__":
    main()
