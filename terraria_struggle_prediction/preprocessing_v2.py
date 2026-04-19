"""
Preprocessing V2 — Addresses EDA findings:
1. Teleport artifact detection & clipping for movement features
2. Onset detection task label generation
3. Health-derived features (delta, trend)
4. Cleaned feature set (drop near-constant item columns)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import re
import warnings
warnings.filterwarnings('ignore')

# ── Config ──────────────────────────────────────────────────────────────
DATA_ROOT = Path(__file__).parent.parent / "Terraria Dataset"
QUEST_MAP = {"Q1": "TrainingQ1", "Q2": "TrainingQ2", "Q3": "TrainingQ3"}
PLAYERS = [f"P{i}" for i in range(10, 22)]
FILE_PATTERNS = {
    "Q1": "{player}_MITDMQuest.csv",
    "Q2": "{player}_MITDMQuestCombat.csv",
    "Q3": "{player}_MITDMQuestCraft.csv",
}
FILE_OVERRIDES = {("P12", "Q2"): "P12_MITDMQuestCombat2.csv"}

# Teleport detection threshold (frames at 60fps)
# Empirically: normal movement max ~500 units/frame, teleport > 2000
TELEPORT_THRESHOLD = 2000.0

# Item columns that are constant in 24+/36 sessions — drop them
DROP_ITEM_COLS = [
    'Silver Ore', 'Metal Fishing Rod', 'Hanging Moonglow', 'Hanging Waterleaf',
    'Lead Ore', 'Hanging Fireblossom', 'Hanging Daybloom', 'Work Bench',
    'Dirt Block', 'Stone Block', 'Copper Shortsword', 'Copper Bow', 'Spear',
    'Wand of Sparking', 'Wooden Yoyo', 'Boomstick', 'Copper Pickaxe',
    'Magic Mirror', 'Copper Axe', 'Wood',
]

# Keep these item columns (variable enough)
KEEP_ITEM_COLS = ['Cobweb', 'Torch']

FPS = 60  # game runs at ~60 fps


def get_csv_path(player: str, quest: str) -> Path:
    key = (player, quest)
    if key in FILE_OVERRIDES:
        fname = FILE_OVERRIDES[key]
    else:
        fname = FILE_PATTERNS[quest].format(player=player)
    return DATA_ROOT / QUEST_MAP[quest] / fname


def parse_fraction(s, default_current=0, default_max=100):
    """Parse 'X / Y' format, return (current, max)."""
    if pd.isna(s):
        return default_current, default_max
    m = re.match(r'(\d+)\s*/\s*(\d+)', str(s))
    if m:
        return int(m.group(1)), int(m.group(2))
    try:
        return int(s), default_max
    except:
        return default_current, default_max


def load_and_clean_session(player: str, quest: str) -> Optional[pd.DataFrame]:
    """Load a single session with cleaned features."""
    path = get_csv_path(player, quest)
    if not path.exists():
        return None

    df = pd.read_csv(path)

    # ── Parse special columns ───────────────────────────────────────
    # Struggled label
    df['Struggled'] = (df['Struggled'].astype(str).str.strip().str.lower() == 'true').astype(int)

    # Health → current, max, ratio
    hp = df['Current Health'].apply(parse_fraction)
    df['Health_Current'] = hp.apply(lambda x: x[0]).astype(float)
    df['Health_Max'] = hp.apply(lambda x: x[1]).astype(float)
    df['Health_Ratio'] = df['Health_Current'] / df['Health_Max'].replace(0, 1)

    # Enemies killed → current, target
    ek = df['Enemies Killed'].apply(lambda s: parse_fraction(s, 0, 0))
    df['Enemies_Killed_Current'] = ek.apply(lambda x: x[0]).astype(float)
    df['Enemies_Killed_Target'] = ek.apply(lambda x: x[1]).astype(float)

    # Type / Mechanic (keep as-is for analysis)
    df['Type'] = df['Type'].astype(str).str.strip()
    df['Mechanic'] = df['Mechanic'].astype(str).str.strip()

    # Boolean columns
    for col in ['Quest Started', 'Quest Completed', 'Player Hitting Enemy', 'Using MineCart']:
        if col in df.columns:
            df[col] = (df[col].astype(str).str.strip().str.lower() == 'true').astype(int)

    # Chatting With NPC: -1 = not chatting → 0, else → 1
    if 'Chatting With NPC' in df.columns:
        df['Chatting_With_NPC'] = (df['Chatting With NPC'].astype(str).str.strip() != '-1').astype(int)

    # UI Interaction → categorical encoding
    ui_map = {
        'Closed inventory': 1, 'Opened inventory': 2,
        'Closed crafting menu': 3, 'Opened crafting menu': 4,
        'Opened inventory and crafting menu': 5,
        'Opened inventory and chest': 6,
    }
    if 'UI Interaction' in df.columns:
        df['UI_Interaction'] = df['UI Interaction'].map(ui_map).fillna(0).astype(int)

    # ── Derived features ────────────────────────────────────────────
    # Position deltas
    df['dX'] = df['X'].diff().fillna(0)
    df['dY'] = df['Y'].diff().fillna(0)
    df['raw_movement'] = np.sqrt(df['dX']**2 + df['dY']**2)

    # ACTION ITEM #1: Teleport artifact detection
    df['is_teleport'] = (df['raw_movement'] > TELEPORT_THRESHOLD).astype(int)
    df['movement'] = df['raw_movement'].clip(upper=TELEPORT_THRESHOLD)
    # Also zero out teleport frames entirely
    df.loc[df['is_teleport'] == 1, 'movement'] = 0.0

    # Health-derived features
    df['Health_Delta'] = df['Health_Ratio'].diff().fillna(0)
    # Health trend: rolling mean over last 60 frames (1 second)
    df['Health_Trend_1s'] = df['Health_Ratio'].rolling(60, min_periods=1).mean()
    # Health trend: rolling mean over last 300 frames (5 seconds)
    df['Health_Trend_5s'] = df['Health_Ratio'].rolling(300, min_periods=1).mean()
    # Health drop: current - trend (negative = declining)
    df['Health_Drop_1s'] = df['Health_Ratio'] - df['Health_Trend_1s']

    # Control binding change rate (key behavioral feature)
    df['Control_Changed'] = (df['Control Binding Used'] != df['Control Binding Used'].shift(1)).astype(int)
    df['Control_Rate_1s'] = df['Control_Changed'].rolling(60, min_periods=1).mean()
    df['Control_Rate_5s'] = df['Control_Changed'].rolling(300, min_periods=1).mean()

    # Death count delta
    df['Death_Delta'] = df['Number Of Times Died'].diff().fillna(0).clip(lower=0)

    # Hitting enemy rate
    df['Hit_Rate_1s'] = df['Player Hitting Enemy'].rolling(60, min_periods=1).mean()

    # ── Onset labels ────────────────────────────────────────────────
    # Mark struggle onset frames (transition from 0→1)
    df['struggle_diff'] = df['Struggled'].diff().fillna(0)
    df['is_onset'] = (df['struggle_diff'] == 1).astype(int)

    # Metadata
    df['player'] = player
    df['quest'] = quest
    df['frame_idx'] = np.arange(len(df))

    return df


def build_onset_labels(df: pd.DataFrame, horizons_seconds: List[float] = [1, 3, 5, 10]) -> pd.DataFrame:
    """
    ACTION ITEM #2: For each frame NOT currently in struggle,
    create binary labels: will struggle onset occur in the next Δ seconds?

    Args:
        df: session dataframe with 'Struggled' and 'is_onset' columns
        horizons_seconds: prediction horizons in seconds

    Returns:
        df with added columns: onset_in_{h}s for each horizon
    """
    struggled = df['Struggled'].values
    onset_frames = np.where(df['is_onset'].values == 1)[0]

    for h in horizons_seconds:
        h_frames = int(h * FPS)
        col_name = f'onset_in_{h}s'
        labels = np.zeros(len(df), dtype=int)

        for onset_f in onset_frames:
            # Label frames in [onset_f - h_frames, onset_f) that are NOT in struggle
            start = max(0, onset_f - h_frames)
            for f in range(start, onset_f):
                if struggled[f] == 0:
                    labels[f] = 1

        df[col_name] = labels

    return df


def get_feature_columns() -> Dict[str, List[str]]:
    """Return organized feature column lists."""
    return {
        'position': ['X', 'Y'],
        'position_derived': ['dX', 'dY', 'movement'],
        'health': ['Health_Current', 'Health_Ratio', 'Health_Delta',
                    'Health_Trend_1s', 'Health_Trend_5s', 'Health_Drop_1s'],
        'combat': ['Enemies_Killed_Current', 'Player Hitting Enemy',
                    'Hit_Rate_1s', 'Number Of Times Died', 'Death_Delta'],
        'behavior': ['Control_Changed', 'Control_Rate_1s', 'Control_Rate_5s'],
        'state': ['Quest Started', 'Quest Completed', 'Chatting_With_NPC',
                   'Using MineCart', 'UI_Interaction'],
        'items': KEEP_ITEM_COLS,
        'teleport_flag': ['is_teleport'],
    }


def get_all_feature_cols() -> List[str]:
    """Flat list of all numeric feature columns."""
    feat_dict = get_feature_columns()
    cols = []
    for group_cols in feat_dict.values():
        cols.extend(group_cols)
    return cols


def get_feature_cols_no_position() -> List[str]:
    """Feature columns excluding X/Y (for ablation)."""
    feat_dict = get_feature_columns()
    cols = []
    for group, group_cols in feat_dict.items():
        if group != 'position':
            cols.extend(group_cols)
    return cols


def create_windows(df: pd.DataFrame, window_size: int, step_size: int,
                   label_col: str = 'Struggled',
                   feature_cols: Optional[List[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sliding windows for sequence modeling.

    Args:
        df: session dataframe
        window_size: number of frames per window
        step_size: stride between windows
        label_col: column to use as label (last frame of window)
        feature_cols: which columns to include as features

    Returns:
        X: (n_windows, window_size, n_features)
        y: (n_windows,)
    """
    if feature_cols is None:
        feature_cols = get_all_feature_cols()

    # Filter to columns that exist in df
    valid_cols = [c for c in feature_cols if c in df.columns]
    features = df[valid_cols].values
    labels = df[label_col].values

    X_list = []
    y_list = []

    for start in range(0, len(df) - window_size + 1, step_size):
        end = start + window_size
        X_list.append(features[start:end])
        y_list.append(labels[end - 1])  # label at window end

    if len(X_list) == 0:
        return np.array([]), np.array([])

    return np.array(X_list), np.array(y_list)


def create_onset_windows(df: pd.DataFrame, window_size: int, step_size: int,
                         horizon_seconds: float = 5.0,
                         feature_cols: Optional[List[str]] = None,
                         exclude_in_struggle: bool = True
                         ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create windows specifically for onset prediction task.
    Only includes windows where the last frame is NOT in struggle.

    Args:
        df: session dataframe with onset labels
        window_size: frames per window
        step_size: stride
        horizon_seconds: which onset horizon to use
        feature_cols: feature columns
        exclude_in_struggle: if True, skip windows ending in struggle

    Returns:
        X: (n_windows, window_size, n_features)
        y: (n_windows,) — 1 if onset will occur within horizon
    """
    if feature_cols is None:
        feature_cols = get_all_feature_cols()

    valid_cols = [c for c in feature_cols if c in df.columns]
    features = df[valid_cols].values
    struggled = df['Struggled'].values
    onset_col = f'onset_in_{int(horizon_seconds)}s'

    if onset_col not in df.columns:
        raise ValueError(f"Column {onset_col} not found. Run build_onset_labels first.")

    onset_labels = df[onset_col].values

    X_list = []
    y_list = []

    for start in range(0, len(df) - window_size + 1, step_size):
        end = start + window_size
        last_frame = end - 1

        # Skip if last frame is already in struggle
        if exclude_in_struggle and struggled[last_frame] == 1:
            continue

        X_list.append(features[start:end])
        y_list.append(onset_labels[last_frame])

    if len(X_list) == 0:
        return np.array([]), np.array([])

    return np.array(X_list), np.array(y_list)


def load_all_sessions(quests: List[str] = None,
                      onset_horizons: List[float] = [1, 3, 5, 10]
                      ) -> Dict[Tuple[str, str], pd.DataFrame]:
    """Load and preprocess all sessions."""
    if quests is None:
        quests = list(QUEST_MAP.keys())

    sessions = {}
    for p in PLAYERS:
        for q in quests:
            df = load_and_clean_session(p, q)
            if df is not None:
                df = build_onset_labels(df, onset_horizons)
                sessions[(p, q)] = df
                n_onsets = df['is_onset'].sum()
                print(f"  {p} {q}: {len(df)} frames, "
                      f"struggle={df['Struggled'].mean():.1%}, "
                      f"onsets={n_onsets}, "
                      f"teleports={df['is_teleport'].sum()}")
    return sessions


# ── Verification ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading all sessions with V2 preprocessing...")
    sessions = load_all_sessions()

    print(f"\nTotal sessions: {len(sessions)}")

    # Verify teleport detection
    total_teleports = sum(df['is_teleport'].sum() for df in sessions.values())
    total_frames = sum(len(df) for df in sessions.values())
    print(f"Teleport frames detected: {total_teleports}/{total_frames} "
          f"({total_teleports/total_frames:.4%})")

    # Verify onset labels
    for h in [1, 3, 5, 10]:
        col = f'onset_in_{h}s'
        total_pos = sum(df[col].sum() for df in sessions.values())
        total_eligible = sum((df['Struggled'] == 0).sum() for df in sessions.values())
        print(f"Onset within {h}s: {total_pos} positive frames "
              f"({total_pos/total_eligible:.2%} of non-struggle frames)")

    # Verify feature columns
    feat_cols = get_all_feature_cols()
    sample_df = list(sessions.values())[0]
    missing = [c for c in feat_cols if c not in sample_df.columns]
    print(f"\nFeature columns: {len(feat_cols)}")
    if missing:
        print(f"  WARNING — missing columns: {missing}")
    else:
        print(f"  All columns present.")

    # Demo: create onset windows for one session
    sample_key = list(sessions.keys())[0]
    sample_df = sessions[sample_key]
    X, y = create_onset_windows(sample_df, window_size=120, step_size=60,
                                 horizon_seconds=5.0)
    print(f"\nDemo onset windows ({sample_key[0]} {sample_key[1]}):")
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}, positive rate: {y.mean():.2%}")
