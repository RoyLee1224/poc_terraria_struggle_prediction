"""
步驟 1: 數據預處理模組
處理 Terraria 遊戲遙測數據，包含：
1. CSV 讀取與清理
2. 特殊格式處理（如 "100 / 100" 血量格式）
3. 數值標準化
4. 類別編碼
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Dict, Tuple, List
import re
import warnings
warnings.filterwarnings('ignore')


class TerrariaDataPreprocessor:
    """Terraria 數據預處理器"""

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.feature_names: List[str] = []
        self.num_features: int = 0

    def parse_health(self, health_str: str) -> float:
        """
        解析血量字符串格式: "100 / 100" -> 100.0
        返回當前血量（不考慮最大值）
        """
        if pd.isna(health_str):
            return 0.0

        try:
            # 提取 "current / max" 中的 current
            match = re.match(r'(\d+)\s*/\s*\d+', str(health_str))
            if match:
                return float(match.group(1))
            else:
                return float(health_str)
        except:
            return 0.0

    def parse_enemies_killed(self, killed_str: str) -> int:
        """
        解析擊殺數格式: "5 / 10" -> 5
        返回當前擊殺數
        """
        if pd.isna(killed_str):
            return 0

        try:
            match = re.match(r'(\d+)\s*/\s*\d+', str(killed_str))
            if match:
                return int(match.group(1))
            else:
                return int(killed_str)
        except:
            return 0

    def parse_ui_interaction(self, ui_str: str) -> int:
        """
        將 UI 交互類型轉換為數值編碼
        例如: "Closed inventory" -> 1, "Opened inventory" -> 2
        """
        if pd.isna(ui_str) or ui_str == 'None':
            return 0

        # 簡單映射（可根據實際數據調整）
        ui_map = {
            'Closed inventory': 1,
            'Opened inventory': 2,
            'Closed crafting menu': 3,
            'Opened crafting menu': 4,
        }
        return ui_map.get(ui_str, 0)

    def parse_struggled_label(self, struggled_val) -> int:
        """
        解析掙扎標籤: "True" -> 1, "False" -> 0
        """
        if pd.isna(struggled_val):
            return 0

        if isinstance(struggled_val, bool):
            return int(struggled_val)

        struggled_str = str(struggled_val).strip().lower()
        return 1 if struggled_str == 'true' else 0

    def load_and_clean_csv(self, csv_path: str) -> pd.DataFrame:
        """
        讀取並清理單一 CSV 文件

        Args:
            csv_path: CSV 文件路徑

        Returns:
            清理後的 DataFrame
        """
        print(f"[預處理] 讀取文件: {csv_path}")

        # 讀取 CSV
        df = pd.read_csv(csv_path)

        print(f"  - 原始樣本數: {len(df)}")
        print(f"  - 原始特徵數: {len(df.columns)}")

        # ========== 1. 處理特殊格式欄位 ==========
        # 血量
        if 'Current Health' in df.columns:
            df['Current Health'] = df['Current Health'].apply(self.parse_health)

        # 擊殺數
        if 'Enemies Killed' in df.columns:
            df['Enemies Killed'] = df['Enemies Killed'].apply(self.parse_enemies_killed)

        # UI 交互
        if 'UI Interaction' in df.columns:
            df['UI Interaction'] = df['UI Interaction'].apply(self.parse_ui_interaction)

        # 掙扎標籤
        if 'Struggled' in df.columns:
            df['Struggled'] = df['Struggled'].apply(self.parse_struggled_label)

        # ========== 2. 處理布林型欄位 ==========
        boolean_cols = [
            'Quest Started', 'Quest Completed',
            'Chatting With NPC', 'Player Hitting Enemy',
            'Using MineCart'
        ]

        for col in boolean_cols:
            if col in df.columns:
                df[col] = df[col].astype(str).str.lower().map({'true': 1, 'false': 0}).fillna(0).astype(int)

        # ========== 3. 處理 NPC ID (Chatting With NPC) ==========
        if 'Chatting With NPC' in df.columns:
            # 如果值為 -1 表示沒有對話，轉為 0
            df['Chatting With NPC'] = df['Chatting With NPC'].apply(
                lambda x: 0 if x == -1 or x == '-1' else 1
            )

        # ========== 4. 填補缺失值 ==========
        # 數值型欄位用中位數填補
        numerical_cols = ['X', 'Y', 'Current Health', 'Number Of Times Died', 'Enemies Killed']
        for col in numerical_cols:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].median())

        # 類別型欄位用 "Unknown" 填補
        categorical_cols = ['Tile at Location', 'Control Binding Used', 'Item Held By Player']
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].fillna('Unknown')

        print(f"  - 清理後樣本數: {len(df)}")
        print(f"  - 掙扎樣本比例: {df['Struggled'].mean():.2%}")

        return df

    def encode_features(self, df: pd.DataFrame, fit: bool = True) -> np.ndarray:
        """
        特徵編碼與標準化

        Args:
            df: 清理後的 DataFrame
            fit: 是否擬合編碼器（訓練集用 True，測試集用 False）

        Returns:
            編碼後的特徵矩陣 (N, num_features)
        """
        print(f"[特徵編碼] fit={fit}")

        feature_list = []

        # ========== 1. 數值型特徵 ==========
        numerical_cols = ['X', 'Y', 'Current Health', 'Number Of Times Died', 'Enemies Killed']
        numerical_data = df[numerical_cols].values

        if fit:
            numerical_data = self.scaler.fit_transform(numerical_data)
        else:
            numerical_data = self.scaler.transform(numerical_data)

        feature_list.append(numerical_data)

        # ========== 2. 類別型特徵 (Label Encoding) ==========
        categorical_cols = ['Tile at Location', 'Control Binding Used', 'Item Held By Player']

        for col in categorical_cols:
            if col not in df.columns:
                continue

            if fit:
                self.label_encoders[col] = LabelEncoder()
                encoded = self.label_encoders[col].fit_transform(df[col].astype(str))
            else:
                # 處理測試集中未見過的類別
                encoded = df[col].astype(str).apply(
                    lambda x: self.label_encoders[col].transform([x])[0]
                    if x in self.label_encoders[col].classes_ else -1
                ).values  # 轉換為 numpy array

            feature_list.append(encoded.reshape(-1, 1))

        # ========== 3. 布林型特徵 ==========
        boolean_cols = [
            'Quest Started', 'Quest Completed',
            'Chatting With NPC', 'Player Hitting Enemy',
            'Using MineCart', 'UI Interaction'
        ]

        for col in boolean_cols:
            if col in df.columns:
                feature_list.append(df[[col]].values)

        # ========== 4. 合併所有特徵 ==========
        features = np.hstack(feature_list)

        if fit:
            self.num_features = features.shape[1]
            self.feature_names = (
                numerical_cols +
                categorical_cols +
                [col for col in boolean_cols if col in df.columns]
            )
            print(f"  - 總特徵數: {self.num_features}")
            print(f"  - 特徵名稱: {self.feature_names}")

        return features

    def process_dataset(self, csv_paths: List[str], fit: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        處理多個 CSV 文件並合併

        Args:
            csv_paths: CSV 文件路徑列表
            fit: 是否擬合編碼器

        Returns:
            features: 特徵矩陣 (N, num_features)
            labels: 標籤向量 (N,)
        """
        all_features = []
        all_labels = []

        for csv_path in csv_paths:
            # 讀取與清理
            df = self.load_and_clean_csv(csv_path)

            # 特徵編碼
            features = self.encode_features(df, fit=fit)
            labels = df['Struggled'].values

            all_features.append(features)
            all_labels.append(labels)

            # 只在第一個文件時 fit
            fit = False

        # 合併所有數據
        features = np.vstack(all_features)
        labels = np.hstack(all_labels)

        print(f"\n[數據集統計]")
        print(f"  - 總樣本數: {len(labels)}")
        print(f"  - 特徵維度: {features.shape[1]}")
        print(f"  - 掙扎樣本: {labels.sum()} ({labels.mean():.2%})")
        print(f"  - 正常樣本: {(1-labels).sum()} ({(1-labels.mean()):.2%})")

        return features, labels


if __name__ == "__main__":
    # 測試預處理器
    import glob
    import os

    # 獲取所有訓練數據
    data_dir = "../../Terraria Dataset/TrainingQ1"
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))[:3]  # 先用 3 個文件測試

    # 初始化預處理器
    preprocessor = TerrariaDataPreprocessor()

    # 處理數據
    features, labels = preprocessor.process_dataset(csv_files, fit=True)

    print(f"\n[測試完成]")
    print(f"Features shape: {features.shape}")
    print(f"Labels shape: {labels.shape}")
