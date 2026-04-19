"""
Action Item #3: RF Baseline on Onset Prediction Task
=====================================================
Runs Random Forest on the onset prediction task with LOPO CV.
Reports per-player AUC breakdown + mean, for each horizon.
Also runs state classification as secondary task for comparison.

Output: console summary + figures in eda_figures/
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, f1_score
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from preprocessing_v2 import (
    load_all_sessions, create_onset_windows, create_windows,
    get_all_feature_cols, get_feature_cols_no_position, PLAYERS, QUEST_MAP
)

FIG_DIR = Path(__file__).parent / "eda_figures"
FIG_DIR.mkdir(exist_ok=True)

# ── Config ──────────────────────────────────────────────────────────────
WINDOW_SIZE = 120       # 2 seconds
STEP_SIZE = 60          # 1 second stride
HORIZONS = [1, 3, 5, 10]  # onset prediction horizons in seconds
RF_PARAMS = dict(n_estimators=200, max_depth=15, min_samples_leaf=10,
                 class_weight='balanced', random_state=42, n_jobs=-1)


def flatten_window(X: np.ndarray) -> np.ndarray:
    """Flatten (n_windows, window_size, n_features) → (n_windows, window_size * n_features).
    For RF, we also add aggregated stats per feature."""
    n, w, f = X.shape
    # Option 1: just use last frame (baseline)
    last_frame = X[:, -1, :]
    # Option 2: add mean, std, min, max over window
    mean_feat = X.mean(axis=1)
    std_feat = X.std(axis=1)
    min_feat = X.min(axis=1)
    max_feat = X.max(axis=1)
    # Option 3: add delta (last - first)
    delta_feat = X[:, -1, :] - X[:, 0, :]
    return np.hstack([last_frame, mean_feat, std_feat, min_feat, max_feat, delta_feat])


def run_lopo_onset(sessions, horizon, feature_cols, task_name="onset"):
    """Run LOPO CV for onset prediction at a given horizon."""
    results = []

    for test_player in PLAYERS:
        # Collect test data
        X_test_list, y_test_list = [], []
        X_train_list, y_train_list = [], []

        for (p, q), df in sessions.items():
            if task_name == "onset":
                X, y = create_onset_windows(df, WINDOW_SIZE, STEP_SIZE,
                                            horizon_seconds=horizon,
                                            feature_cols=feature_cols)
            else:  # state classification
                X, y = create_windows(df, WINDOW_SIZE, STEP_SIZE,
                                      label_col='Struggled',
                                      feature_cols=feature_cols)

            if len(X) == 0:
                continue

            if p == test_player:
                X_test_list.append(X)
                y_test_list.append(y)
            else:
                X_train_list.append(X)
                y_train_list.append(y)

        if not X_test_list or not X_train_list:
            results.append({'player': test_player, 'auc_roc': np.nan,
                          'auc_pr': np.nan, 'f1': np.nan,
                          'n_test': 0, 'pos_rate': 0})
            continue

        X_train = flatten_window(np.vstack(X_train_list))
        y_train = np.hstack(y_train_list)
        X_test = flatten_window(np.vstack(X_test_list))
        y_test = np.hstack(y_test_list)

        # Handle edge cases
        if len(np.unique(y_test)) < 2 or len(np.unique(y_train)) < 2:
            results.append({'player': test_player, 'auc_roc': np.nan,
                          'auc_pr': np.nan, 'f1': np.nan,
                          'n_test': len(y_test),
                          'pos_rate': y_test.mean() if len(y_test) > 0 else 0})
            continue

        # Train RF
        clf = RandomForestClassifier(**RF_PARAMS)
        clf.fit(X_train, y_train)

        # Predict
        y_prob = clf.predict_proba(X_test)[:, 1]
        y_pred = clf.predict(X_test)

        # Metrics
        auc_roc = roc_auc_score(y_test, y_prob)
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        auc_pr = auc(recall, precision)
        f1 = f1_score(y_test, y_pred)

        results.append({
            'player': test_player, 'auc_roc': auc_roc,
            'auc_pr': auc_pr, 'f1': f1,
            'n_test': len(y_test), 'pos_rate': y_test.mean()
        })

    return pd.DataFrame(results)


def main():
    print("Loading sessions...")
    sessions = load_all_sessions()

    feature_cols = get_all_feature_cols()
    feature_cols_no_pos = get_feature_cols_no_position()

    # ── Primary task: Onset prediction ──────────────────────────────
    print("\n" + "="*72)
    print("PRIMARY TASK: Onset Prediction (RF Baseline, LOPO)")
    print(f"Window={WINDOW_SIZE}, Step={STEP_SIZE}")
    print("="*72)

    all_onset_results = {}
    for h in HORIZONS:
        print(f"\n--- Horizon = {h}s ---")
        res = run_lopo_onset(sessions, h, feature_cols, task_name="onset")
        all_onset_results[h] = res

        valid = res.dropna(subset=['auc_roc'])
        print(f"  Mean AUC-ROC: {valid['auc_roc'].mean():.3f} ± {valid['auc_roc'].std():.3f}")
        print(f"  Mean AUC-PR:  {valid['auc_pr'].mean():.3f} ± {valid['auc_pr'].std():.3f}")
        print(f"  Mean F1:      {valid['f1'].mean():.3f} ± {valid['f1'].std():.3f}")
        print(f"  Per-player AUC-ROC:")
        for _, r in res.iterrows():
            status = f"{r['auc_roc']:.3f}" if not np.isnan(r['auc_roc']) else "N/A (no positive or single class)"
            print(f"    {r['player']}: {status} (n={r['n_test']:.0f}, pos={r['pos_rate']:.1%})")

    # ── Secondary task: State classification ────────────────────────
    print("\n" + "="*72)
    print("SECONDARY TASK: State Classification (RF Baseline, LOPO)")
    print("="*72)

    state_res = run_lopo_onset(sessions, horizon=None, feature_cols=feature_cols,
                                task_name="state")
    valid = state_res.dropna(subset=['auc_roc'])
    print(f"  Mean AUC-ROC: {valid['auc_roc'].mean():.3f} ± {valid['auc_roc'].std():.3f}")
    print(f"  Mean AUC-PR:  {valid['auc_pr'].mean():.3f} ± {valid['auc_pr'].std():.3f}")
    print(f"  Mean F1:      {valid['f1'].mean():.3f} ± {valid['f1'].std():.3f}")
    print(f"  Per-player AUC-ROC:")
    for _, r in state_res.iterrows():
        status = f"{r['auc_roc']:.3f}" if not np.isnan(r['auc_roc']) else "N/A"
        print(f"    {r['player']}: {status} (n={r['n_test']:.0f}, pos={r['pos_rate']:.1%})")

    # ── X/Y ablation ───────────────────────────────────────────────
    print("\n" + "="*72)
    print("ABLATION: Onset (5s) without X/Y position features")
    print("="*72)

    ablation_res = run_lopo_onset(sessions, horizon=5,
                                   feature_cols=feature_cols_no_pos,
                                   task_name="onset")
    valid_abl = ablation_res.dropna(subset=['auc_roc'])
    onset5_valid = all_onset_results[5].dropna(subset=['auc_roc'])
    print(f"  With X/Y:    AUC-ROC = {onset5_valid['auc_roc'].mean():.3f} ± {onset5_valid['auc_roc'].std():.3f}")
    print(f"  Without X/Y: AUC-ROC = {valid_abl['auc_roc'].mean():.3f} ± {valid_abl['auc_roc'].std():.3f}")
    delta = onset5_valid['auc_roc'].mean() - valid_abl['auc_roc'].mean()
    print(f"  Delta: {delta:+.3f} ({'X/Y helps' if delta > 0.01 else 'X/Y is location leakage' if delta > 0.05 else 'minimal difference'})")

    # ── Summary table ──────────────────────────────────────────────
    print("\n" + "="*72)
    print("SUMMARY TABLE")
    print("="*72)
    print(f"{'Task':<30} {'AUC-ROC':>10} {'AUC-PR':>10} {'F1':>10}")
    print("-"*62)
    for h in HORIZONS:
        v = all_onset_results[h].dropna(subset=['auc_roc'])
        print(f"{'Onset ' + str(h) + 's':<30} {v['auc_roc'].mean():>10.3f} {v['auc_pr'].mean():>10.3f} {v['f1'].mean():>10.3f}")
    v = state_res.dropna(subset=['auc_roc'])
    print(f"{'State Classification':<30} {v['auc_roc'].mean():>10.3f} {v['auc_pr'].mean():>10.3f} {v['f1'].mean():>10.3f}")
    v = ablation_res.dropna(subset=['auc_roc'])
    print(f"{'Onset 5s (no X/Y)':<30} {v['auc_roc'].mean():>10.3f} {v['auc_pr'].mean():>10.3f} {v['f1'].mean():>10.3f}")


if __name__ == "__main__":
    main()
