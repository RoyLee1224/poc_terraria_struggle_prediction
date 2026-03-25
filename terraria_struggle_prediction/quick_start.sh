#!/bin/bash

# Terraria 玩家掙扎預測 - 快速開始腳本

echo "========================================================================"
echo "Terraria 玩家掙扎預測專題 - 快速開始"
echo "========================================================================"

# 1. 測試所有模組
echo ""
echo "[步驟 1] 測試所有模組..."
python test_modules.py

if [ $? -ne 0 ]; then
    echo "❌ 模組測試失敗，請檢查環境配置"
    exit 1
fi

# 2. 訓練模型（使用少量數據快速測試）
echo ""
echo "[步驟 2] 開始訓練模型（使用 3 個文件快速測試）..."
python main.py --mode train --model_type transformer --num_files 3 --epochs 5 --batch_size 16

if [ $? -ne 0 ]; then
    echo "❌ 訓練失敗"
    exit 1
fi

# 3. 可解釋性分析
echo ""
echo "[步驟 3] 生成可解釋性分析..."
python main.py --mode interpret --model_type transformer

echo ""
echo "========================================================================"
echo "✓ 快速開始完成！"
echo "========================================================================"
echo ""
echo "接下來可以："
echo "  1. 查看訓練結果: ls -l results/"
echo "  2. 查看模型 checkpoint: ls -l checkpoints/"
echo "  3. 使用更多數據訓練: python main.py --mode train --num_files -1 --epochs 50"
echo ""
