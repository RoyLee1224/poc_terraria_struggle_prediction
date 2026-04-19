"""
Terraria Struggle Prediction — Comprehensive EDA
==================================================
4-Layer EDA following data-first methodology.
Each section answers specific questions with numbers/figures.

Run: python eda_notebook.py
Output: eda_figures/ directory + console summary
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from scipy import stats
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# ── Config ──────────────────────────────────────────────────────────────
DATA_ROOT = Path(__file__).parent.parent / "Terraria Dataset"
FIG_DIR = Path(__file__).parent / "eda_figures"
FIG_DIR.mkdir(exist_ok=True)

QUEST_MAP = {
    "Q1": "TrainingQ1",
    "Q2": "TrainingQ2",
    "Q3": "TrainingQ3",
}

PLAYERS = [f"P{i}" for i in range(10, 22)]

# File name patterns per quest
FILE_PATTERNS = {
    "Q1": "{player}_MITDMQuest.csv",
    "Q2": "{player}_MITDMQuestCombat.csv",
    "Q3": "{player}_MITDMQuestCraft.csv",
}
# P12 Q2 has a special filename
FILE_OVERRIDES = {("P12", "Q2"): "P12_MITDMQuestCombat2.csv"}


def get_csv_path(player, quest):
    key = (player, quest)
    if key in FILE_OVERRIDES:
        fname = FILE_OVERRIDES[key]
    else:
        fname = FILE_PATTERNS[quest].format(player=player)
    return DATA_ROOT / QUEST_MAP[quest] / fname


def parse_health(h):
    """'100 / 100' -> (100, 100)"""
    if pd.isna(h):
        return 0.0, 100.0
    import re
    m = re.match(r'(\d+)\s*/\s*(\d+)', str(h))
    if m:
        return float(m.group(1)), float(m.group(2))
    try:
        return float(h), 100.0
    except:
        return 0.0, 100.0


def parse_enemies_killed(s):
    if pd.isna(s):
        return 0, 0
    import re
    m = re.match(r'(\d+)\s*/\s*(\d+)', str(s))
    if m:
        return int(m.group(1)), int(m.group(2))
    try:
        return int(s), 0
    except:
        return 0, 0


def load_session(player, quest):
    """Load and minimally parse a single session."""
    path = get_csv_path(player, quest)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    # Parse struggled
    df['Struggled'] = df['Struggled'].astype(str).str.strip().str.lower().map({'true': 1, 'false': 0}).fillna(0).astype(int)
    # Parse health
    health_parsed = df['Current Health'].apply(parse_health)
    df['Health_Current'] = health_parsed.apply(lambda x: x[0])
    df['Health_Max'] = health_parsed.apply(lambda x: x[1])
    df['Health_Ratio'] = df['Health_Current'] / df['Health_Max'].replace(0, 1)
    # Parse enemies killed
    ek_parsed = df['Enemies Killed'].apply(parse_enemies_killed)
    df['Enemies_Killed_Current'] = ek_parsed.apply(lambda x: x[0])
    df['Enemies_Killed_Target'] = ek_parsed.apply(lambda x: x[1])
    # Parse Type and Mechanic for struggle detail
    df['Type'] = df['Type'].astype(str).str.strip()
    df['Mechanic'] = df['Mechanic'].astype(str).str.strip()
    df['frame_idx'] = np.arange(len(df))
    df['player'] = player
    df['quest'] = quest
    return df


# ── Load all data ───────────────────────────────────────────────────────
print("Loading all 36 sessions...")
sessions = {}
for p in PLAYERS:
    for q in QUEST_MAP:
        df = load_session(p, q)
        if df is not None:
            sessions[(p, q)] = df
            print(f"  {p} {q}: {len(df)} frames, struggle={df['Struggled'].mean():.1%}")

all_data = pd.concat(sessions.values(), ignore_index=True)
print(f"\nTotal: {len(all_data)} frames across {len(sessions)} sessions")

# ========================================================================
# LAYER 1: Dataset-level sanity check
# ========================================================================
print("\n" + "="*72)
print("LAYER 1: Dataset-level Sanity Check")
print("="*72)

# ── 1.1 Session summary table ──────────────────────────────────────────
summary_rows = []
for (p, q), df in sorted(sessions.items()):
    n_frames = len(df)
    struggle_rate = df['Struggled'].mean()
    # Count struggle episodes (runs of consecutive 1s)
    diff = df['Struggled'].diff().fillna(df['Struggled']).astype(int)
    n_episodes = (diff == 1).sum()
    # Episode lengths
    if n_episodes > 0:
        runs = []
        in_run = False
        run_len = 0
        for v in df['Struggled']:
            if v == 1:
                run_len += 1
                in_run = True
            else:
                if in_run:
                    runs.append(run_len)
                    run_len = 0
                    in_run = False
        if in_run:
            runs.append(run_len)
        ep_lengths = runs
    else:
        ep_lengths = []

    is_degenerate = (struggle_rate == 0.0 or struggle_rate == 1.0 or n_episodes <= 1)

    # Cognitive vs performative
    struggle_frames = df[df['Struggled'] == 1]
    n_cognitive = (struggle_frames['Type'] == 'Cognitive').sum()
    n_performative = (struggle_frames['Type'] == 'Performative').sum()

    summary_rows.append({
        'player': p, 'quest': q, 'n_frames': n_frames,
        'struggle_rate': struggle_rate,
        'n_episodes': n_episodes,
        'ep_median': np.median(ep_lengths) if ep_lengths else 0,
        'ep_mean': np.mean(ep_lengths) if ep_lengths else 0,
        'ep_min': np.min(ep_lengths) if ep_lengths else 0,
        'ep_max': np.max(ep_lengths) if ep_lengths else 0,
        'degenerate': is_degenerate,
        'n_cognitive': n_cognitive,
        'n_performative': n_performative,
    })

summary_df = pd.DataFrame(summary_rows)

# Print degenerate sessions
print("\n[Q1.1] Degenerate sessions (0%, 100% struggle, or ≤1 episode):")
degen = summary_df[summary_df['degenerate']]
if len(degen) > 0:
    for _, r in degen.iterrows():
        print(f"  {r['player']} {r['quest']}: {r['n_frames']} frames, "
              f"struggle={r['struggle_rate']:.1%}, episodes={r['n_episodes']}")
else:
    print("  None found.")

print(f"\n[Q1.1] Answer: {len(degen)}/{len(summary_df)} sessions are degenerate.")

# ── 1.2 Struggle rate heatmap ──────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Frame-level struggle rate
pivot_rate = summary_df.pivot(index='player', columns='quest', values='struggle_rate')
sns.heatmap(pivot_rate, annot=True, fmt='.1%', cmap='YlOrRd', ax=axes[0],
            vmin=0, vmax=1)
axes[0].set_title('Struggle Rate (frame-level)')

# Episode count
pivot_ep = summary_df.pivot(index='player', columns='quest', values='n_episodes')
sns.heatmap(pivot_ep, annot=True, fmt='.0f', cmap='Blues', ax=axes[1])
axes[1].set_title('Number of Struggle Episodes')

# Session length
pivot_len = summary_df.pivot(index='player', columns='quest', values='n_frames')
sns.heatmap(pivot_len, annot=True, fmt='.0f', cmap='Greens', ax=axes[2])
axes[2].set_title('Session Length (frames)')

plt.tight_layout()
plt.savefig(FIG_DIR / 'L1_session_overview.png', dpi=150)
plt.close()
print(f"\n[Fig] L1_session_overview.png saved.")

# ── 1.3 Episode length distribution ───────────────────────────────────
all_ep_lengths = []
for (p, q), df in sessions.items():
    in_run = False
    run_len = 0
    for v in df['Struggled']:
        if v == 1:
            run_len += 1
            in_run = True
        else:
            if in_run:
                all_ep_lengths.append({'player': p, 'quest': q, 'length': run_len})
                run_len = 0
                in_run = False
    if in_run:
        all_ep_lengths.append({'player': p, 'quest': q, 'length': run_len})

ep_df = pd.DataFrame(all_ep_lengths)
print(f"\n[Q1.3] Total struggle episodes: {len(ep_df)}")
if len(ep_df) > 0:
    print(f"  Episode length — min={ep_df['length'].min()}, "
          f"median={ep_df['length'].median():.0f}, "
          f"mean={ep_df['length'].mean():.0f}, "
          f"max={ep_df['length'].max()}")
    print(f"  Episodes per quest: {ep_df.groupby('quest')['length'].count().to_dict()}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # Histogram
    axes[0].hist(ep_df['length'], bins=50, edgecolor='black', alpha=0.7)
    axes[0].axvline(ep_df['length'].median(), color='red', ls='--', label=f"median={ep_df['length'].median():.0f}")
    axes[0].axvline(600, color='blue', ls='--', label='window=600')
    axes[0].axvline(60, color='green', ls='--', label='window=60')
    axes[0].set_xlabel('Episode Length (frames)')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Struggle Episode Length Distribution')
    axes[0].legend()

    # Log scale
    axes[1].hist(ep_df['length'], bins=50, edgecolor='black', alpha=0.7)
    axes[1].set_yscale('log')
    axes[1].axvline(ep_df['length'].median(), color='red', ls='--', label=f"median={ep_df['length'].median():.0f}")
    axes[1].axvline(600, color='blue', ls='--', label='window=600')
    axes[1].axvline(60, color='green', ls='--', label='window=60')
    axes[1].set_xlabel('Episode Length (frames)')
    axes[1].set_ylabel('Count (log)')
    axes[1].set_title('Episode Length Distribution (log scale)')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'L1_episode_length_distribution.png', dpi=150)
    plt.close()
    print(f"[Fig] L1_episode_length_distribution.png saved.")

# ── 1.4 Cognitive vs Performative ──────────────────────────────────────
print(f"\n[Q1.4] Cognitive vs Performative struggle:")
cog_total = summary_df['n_cognitive'].sum()
perf_total = summary_df['n_performative'].sum()
print(f"  Cognitive frames: {cog_total} ({cog_total/(cog_total+perf_total+1e-9):.1%})")
print(f"  Performative frames: {perf_total} ({perf_total/(cog_total+perf_total+1e-9):.1%})")

# Per quest breakdown
for q in ['Q1', 'Q2', 'Q3']:
    sq = summary_df[summary_df['quest'] == q]
    c = sq['n_cognitive'].sum()
    p = sq['n_performative'].sum()
    print(f"  {q}: Cognitive={c}, Performative={p}")


# ========================================================================
# LAYER 2: Label structure & window analysis
# ========================================================================
print("\n" + "="*72)
print("LAYER 2: Label Structure & Window Analysis")
print("="*72)

# ── 2.1 Window boundary crossing analysis ─────────────────────────────
WINDOW_SIZES = [30, 60, 120, 300, 600]

print("\n[Q2.1] Proportion of windows crossing a struggle boundary:")
print(f"{'Window':>8} {'Total Win':>10} {'Cross Bnd':>10} {'% Cross':>8} {'% any-struggle':>15}")

boundary_results = {}
for ws in WINDOW_SIZES:
    n_windows = 0
    n_crossing = 0
    n_any_struggle = 0

    for (p, q), df in sessions.items():
        struggled = df['Struggled'].values
        for start in range(0, len(struggled) - ws + 1, ws // 2):  # 50% overlap
            window = struggled[start:start+ws]
            n_windows += 1
            if window.sum() > 0:
                n_any_struggle += 1
            # Does this window cross a boundary?
            diffs = np.diff(window)
            if np.any(diffs != 0):
                n_crossing += 1

    pct_cross = n_crossing / n_windows if n_windows > 0 else 0
    pct_struggle = n_any_struggle / n_windows if n_windows > 0 else 0
    boundary_results[ws] = {'n_windows': n_windows, 'n_crossing': n_crossing,
                            'pct_cross': pct_cross, 'pct_struggle': pct_struggle}
    print(f"{ws:>8} {n_windows:>10} {n_crossing:>10} {pct_cross:>8.1%} {pct_struggle:>15.1%}")

# ── 2.2 Label aggregation agreement ──────────────────────────────────
print("\n[Q2.2] Label agreement across aggregation strategies (window=600):")
ws = 600
agree_count = 0
disagree_count = 0
disagree_details = defaultdict(int)
total_windows = 0

for (p, q), df in sessions.items():
    struggled = df['Struggled'].values
    for start in range(0, len(struggled) - ws + 1, ws // 2):
        window = struggled[start:start+ws]
        total_windows += 1

        label_any = int(window.sum() > 0)
        label_majority = int(window.mean() > 0.5)
        label_last = int(window[-1])

        if label_any == label_majority == label_last:
            agree_count += 1
        else:
            disagree_count += 1
            key = f"any={label_any},maj={label_majority},last={label_last}"
            disagree_details[key] += 1

print(f"  Total windows: {total_windows}")
print(f"  All-agree: {agree_count} ({agree_count/total_windows:.1%})")
print(f"  Disagree:  {disagree_count} ({disagree_count/total_windows:.1%})")
print(f"  Disagreement patterns:")
for k, v in sorted(disagree_details.items(), key=lambda x: -x[1]):
    print(f"    {k}: {v} ({v/total_windows:.1%})")

# Do the same for multiple window sizes
print("\n[Q2.2b] Agreement rate across window sizes:")
for ws_check in WINDOW_SIZES:
    agree = 0
    total = 0
    for (p, q), df in sessions.items():
        struggled = df['Struggled'].values
        for start in range(0, len(struggled) - ws_check + 1, ws_check // 2):
            window = struggled[start:start+ws_check]
            total += 1
            l_any = int(window.sum() > 0)
            l_maj = int(window.mean() > 0.5)
            l_last = int(window[-1])
            if l_any == l_maj == l_last:
                agree += 1
    print(f"  Window={ws_check:>4}: agreement={agree/total:.1%} (total={total})")

# ── 2.3 Episode length vs window size ─────────────────────────────────
if len(ep_df) > 0:
    print(f"\n[Q2.3] Is episode median >> 600 frames?")
    ep_med = ep_df['length'].median()
    print(f"  Episode median = {ep_med:.0f} frames")
    print(f"  Episode mean = {ep_df['length'].mean():.0f} frames")
    for ws in WINDOW_SIZES:
        pct_longer = (ep_df['length'] > ws).mean()
        print(f"  Episodes longer than window={ws}: {pct_longer:.1%}")
    print(f"  → {'Struggle is persistent (median >> window)' if ep_med > 600 else 'Struggle episodes often shorter than window=600'}")


# ========================================================================
# LAYER 3: Feature-level exploration
# ========================================================================
print("\n" + "="*72)
print("LAYER 3: Feature-level Exploration")
print("="*72)

# ── 3.1 Constant / near-constant features per session ─────────────────
print("\n[Q3.1] Features that are constant or near-constant per session:")

# Item columns (binary inventory flags)
item_cols = ['Hanging Fireblossom', 'Hanging Waterleaf', 'Hanging Moonglow', 'Hanging Daybloom',
             'Copper Shortsword', 'Wooden Yoyo', 'Spear', 'Copper Bow', 'Boomstick',
             'Wand of Sparking', 'Copper Axe', 'Copper Pickaxe', 'Wood', 'Stone Block',
             'Dirt Block', 'Lead Ore', 'Silver Ore', 'Cobweb', 'Work Bench',
             'Metal Fishing Rod', 'Magic Mirror', 'Torch']

const_report = []
for (p, q), df in sessions.items():
    for col in item_cols:
        if col in df.columns:
            nunique = df[col].nunique()
            if nunique <= 1:
                const_report.append({'player': p, 'quest': q, 'feature': col,
                                     'nunique': nunique, 'value': df[col].iloc[0]})

const_df = pd.DataFrame(const_report)
if len(const_df) > 0:
    # Summarize: how many sessions is each feature constant in?
    const_summary = const_df.groupby('feature').size().sort_values(ascending=False)
    print(f"  Features constant in many sessions (out of {len(sessions)}):")
    for feat, cnt in const_summary.items():
        print(f"    {feat}: constant in {cnt}/{len(sessions)} sessions")

# ── 3.2 Continuous feature distributions: struggle vs non-struggle ────
print("\n[Q3.2] Continuous feature distributions (struggle vs non-struggle):")
continuous_feats = ['X', 'Y', 'Health_Current', 'Number Of Times Died',
                    'Enemies_Killed_Current']

struggle_mask = all_data['Struggled'] == 1
non_struggle_mask = all_data['Struggled'] == 0

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.ravel()

for i, feat in enumerate(continuous_feats):
    if feat not in all_data.columns:
        continue
    ax = axes[i]
    data_s = all_data.loc[struggle_mask, feat].dropna()
    data_ns = all_data.loc[non_struggle_mask, feat].dropna()

    # Violin-style comparison
    parts = ax.violinplot([data_ns.values[:10000], data_s.values[:10000]],
                          positions=[0, 1], showmeans=True, showmedians=True)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Non-Struggle', 'Struggle'])
    ax.set_title(feat)

    # KS test
    if len(data_s) > 0 and len(data_ns) > 0:
        ks_stat, ks_p = stats.ks_2samp(data_s.values[:10000], data_ns.values[:10000])
        ax.text(0.5, 0.95, f'KS={ks_stat:.3f}, p={ks_p:.2e}',
                transform=ax.transAxes, ha='center', va='top', fontsize=9)
        print(f"  {feat}: KS={ks_stat:.3f}, p={ks_p:.2e}")

# Remove unused subplot
if len(continuous_feats) < len(axes):
    for j in range(len(continuous_feats), len(axes)):
        axes[j].set_visible(False)

plt.suptitle('Continuous Features: Struggle vs Non-Struggle', fontsize=14)
plt.tight_layout()
plt.savefig(FIG_DIR / 'L3_continuous_feature_distributions.png', dpi=150)
plt.close()
print(f"[Fig] L3_continuous_feature_distributions.png saved.")

# ── 3.3 Categorical feature conditional distributions ─────────────────
print("\n[Q3.3] Categorical feature distributions:")
cat_feats = ['Tile at Location', 'Control Binding Used', 'Item Held By Player', 'UI Interaction']

for feat in cat_feats:
    if feat not in all_data.columns:
        continue
    # Top categories
    top_cats = all_data[feat].value_counts().head(10).index
    contingency = pd.crosstab(all_data[feat].where(all_data[feat].isin(top_cats)),
                               all_data['Struggled'], normalize='columns')
    print(f"\n  {feat} (top 10 categories, column-normalized):")
    print(contingency.to_string(float_format='{:.3f}'.format))

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.ravel()
for i, feat in enumerate(cat_feats):
    if feat not in all_data.columns:
        continue
    ax = axes[i]
    top_cats = all_data[feat].value_counts().head(8).index
    subset = all_data[all_data[feat].isin(top_cats)]
    ct = pd.crosstab(subset[feat], subset['Struggled'], normalize='index')
    ct.plot(kind='barh', stacked=True, ax=ax, color=['#2196F3', '#F44336'])
    ax.set_title(f'{feat}')
    ax.set_xlabel('Proportion')
    ax.legend(['Non-Struggle', 'Struggle'], loc='lower right')

plt.suptitle('Categorical Features: Struggle Rate by Category', fontsize=14)
plt.tight_layout()
plt.savefig(FIG_DIR / 'L3_categorical_feature_distributions.png', dpi=150)
plt.close()
print(f"\n[Fig] L3_categorical_feature_distributions.png saved.")

# ── 3.4 Temporal dynamics: feature trajectories around struggle onset ──
print("\n[Q3.4] Temporal dynamics around struggle onset:")

LOOK_BACK = 300   # 5 seconds before (at 60fps)
LOOK_AHEAD = 300  # 5 seconds after

# Find all struggle onset frames
onset_features = {f: [] for f in ['Health_Ratio', 'X', 'Y', 'Number Of Times Died']}

for (p, q), df in sessions.items():
    struggled = df['Struggled'].values
    diff = np.diff(struggled, prepend=0)
    onsets = np.where(diff == 1)[0]

    for onset in onsets:
        if onset < LOOK_BACK or onset + LOOK_AHEAD >= len(df):
            continue
        for feat in onset_features:
            if feat in df.columns:
                vals = df[feat].values[onset - LOOK_BACK: onset + LOOK_AHEAD]
                onset_features[feat].append(vals)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.ravel()

for i, (feat, traces) in enumerate(onset_features.items()):
    ax = axes[i]
    if len(traces) == 0:
        ax.set_title(f'{feat} (no valid onsets)')
        continue
    traces_arr = np.array(traces)
    mean_trace = np.mean(traces_arr, axis=0)
    std_trace = np.std(traces_arr, axis=0)
    x = np.arange(-LOOK_BACK, LOOK_AHEAD)

    ax.plot(x, mean_trace, color='blue', linewidth=2)
    ax.fill_between(x, mean_trace - std_trace, mean_trace + std_trace, alpha=0.2)
    ax.axvline(0, color='red', ls='--', label='Struggle onset')
    ax.set_xlabel('Frames relative to struggle onset')
    ax.set_ylabel(feat)
    ax.set_title(f'{feat} around struggle onset (n={len(traces)})')
    ax.legend()

plt.suptitle('Feature Trajectories Around Struggle Onset (±5s)', fontsize=14)
plt.tight_layout()
plt.savefig(FIG_DIR / 'L3_temporal_dynamics_onset.png', dpi=150)
plt.close()
print(f"[Fig] L3_temporal_dynamics_onset.png saved.")
print(f"  Onset traces collected: {', '.join(f'{k}={len(v)}' for k,v in onset_features.items())}")

# Also compute behavioral rates
print("\n[Q3.4b] Behavioral rate features around struggle onset:")
# Compute action rates in a rolling window
rate_features = {}
for (p, q), df in sessions.items():
    # Control binding changes (proxy for action rate)
    df['control_changed'] = (df['Control Binding Used'] != df['Control Binding Used'].shift(1)).astype(int)
    # Player hitting enemy
    if 'Player Hitting Enemy' in df.columns:
        df['hitting'] = df['Player Hitting Enemy'].astype(str).str.lower().map({'true': 1, 'false': 0}).fillna(0)
    # Movement rate (delta X + delta Y)
    df['movement'] = np.sqrt(df['X'].diff()**2 + df['Y'].diff()**2).fillna(0)

rate_feats_for_onset = {'control_changed': [], 'movement': []}
for (p, q), df in sessions.items():
    struggled = df['Struggled'].values
    diff = np.diff(struggled, prepend=0)
    onsets = np.where(diff == 1)[0]
    for onset in onsets:
        if onset < LOOK_BACK or onset + LOOK_AHEAD >= len(df):
            continue
        for feat in rate_feats_for_onset:
            if feat in df.columns:
                vals = df[feat].values[onset - LOOK_BACK: onset + LOOK_AHEAD]
                # Smooth with rolling mean (window=30)
                smoothed = pd.Series(vals).rolling(30, min_periods=1).mean().values
                rate_feats_for_onset[feat].append(smoothed)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for i, (feat, traces) in enumerate(rate_feats_for_onset.items()):
    ax = axes[i]
    if len(traces) == 0:
        ax.set_title(f'{feat} (no data)')
        continue
    traces_arr = np.array(traces)
    mean_trace = np.mean(traces_arr, axis=0)
    x = np.arange(-LOOK_BACK, LOOK_AHEAD)
    ax.plot(x, mean_trace, color='blue', linewidth=2)
    ax.axvline(0, color='red', ls='--', label='Struggle onset')
    ax.set_xlabel('Frames relative to onset')
    ax.set_ylabel(f'{feat} (smoothed)')
    ax.set_title(f'{feat} around struggle onset (n={len(traces)})')
    ax.legend()

plt.suptitle('Behavioral Rate Features Around Struggle Onset', fontsize=14)
plt.tight_layout()
plt.savefig(FIG_DIR / 'L3_behavioral_rates_onset.png', dpi=150)
plt.close()
print(f"[Fig] L3_behavioral_rates_onset.png saved.")


# ========================================================================
# LAYER 4: Cross-player variability
# ========================================================================
print("\n" + "="*72)
print("LAYER 4: Cross-Player Variability")
print("="*72)

# ── 4.1 Struggle timing per quest across players ─────────────────────
print("\n[Q4.1] Struggle timing distribution per quest:")
fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=False)

for qi, q in enumerate(['Q1', 'Q2', 'Q3']):
    ax = axes[qi]
    y_pos = 0
    y_labels = []
    for p in PLAYERS:
        if (p, q) not in sessions:
            continue
        df = sessions[(p, q)]
        n = len(df)
        # Normalize time to [0, 1]
        t = np.arange(n) / n
        struggled = df['Struggled'].values

        # Plot struggle segments
        in_seg = False
        seg_start = 0
        for fi in range(n):
            if struggled[fi] == 1 and not in_seg:
                seg_start = fi
                in_seg = True
            elif struggled[fi] == 0 and in_seg:
                ax.barh(y_pos, (fi - seg_start)/n, left=seg_start/n, height=0.6,
                        color='red', alpha=0.7)
                in_seg = False
        if in_seg:
            ax.barh(y_pos, (n - seg_start)/n, left=seg_start/n, height=0.6,
                    color='red', alpha=0.7)

        y_labels.append(p)
        y_pos += 1

    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels)
    ax.set_xlabel('Normalized session time')
    ax.set_title(f'{q}: Struggle timing across players')
    ax.set_xlim(0, 1)

plt.tight_layout()
plt.savefig(FIG_DIR / 'L4_struggle_timing.png', dpi=150)
plt.close()
print(f"[Fig] L4_struggle_timing.png saved.")

# ── 4.2 Player struggle "vocabulary" ─────────────────────────────────
print("\n[Q4.2] Struggle type/mechanic vocabulary per player:")

# Build mechanic profile per player
mechanic_profiles = {}
for p in PLAYERS:
    all_struggle = []
    for q in ['Q1', 'Q2', 'Q3']:
        if (p, q) in sessions:
            df = sessions[(p, q)]
            s = df[df['Struggled'] == 1]
            all_struggle.append(s)
    if all_struggle:
        combined = pd.concat(all_struggle)
        mechanic_counts = combined['Mechanic'].value_counts()
        type_counts = combined['Type'].value_counts()
        mechanic_profiles[p] = {
            'mechanics': mechanic_counts.to_dict(),
            'types': type_counts.to_dict(),
            'total_struggle_frames': len(combined),
        }

print("\n  Player struggle profiles:")
for p, prof in mechanic_profiles.items():
    mechs = ', '.join(f"{k}:{v}" for k, v in list(prof['mechanics'].items())[:5])
    types = ', '.join(f"{k}:{v}" for k, v in prof['types'].items())
    print(f"  {p}: {prof['total_struggle_frames']} struggle frames | Types: {types} | Mechs: {mechs}")

# ── 4.3 Player similarity (Jaccard on struggle timing bins) ───────────
print("\n[Q4.3] Cross-player struggle pattern similarity:")
# For each quest, bin time into 100 bins, compute binary struggle vector, then Jaccard
for q in ['Q1', 'Q2', 'Q3']:
    N_BINS = 100
    profiles = {}
    for p in PLAYERS:
        if (p, q) not in sessions:
            continue
        df = sessions[(p, q)]
        n = len(df)
        bin_size = max(1, n // N_BINS)
        bins = []
        for b in range(N_BINS):
            start = b * bin_size
            end = min((b+1) * bin_size, n)
            bins.append(int(df['Struggled'].values[start:end].mean() > 0.5))
        profiles[p] = np.array(bins)

    if len(profiles) < 2:
        continue

    # Compute pairwise Jaccard
    players_list = sorted(profiles.keys())
    n_p = len(players_list)
    jaccard_matrix = np.zeros((n_p, n_p))
    for i in range(n_p):
        for j in range(n_p):
            a = profiles[players_list[i]]
            b = profiles[players_list[j]]
            intersection = np.sum(a & b)
            union = np.sum(a | b)
            jaccard_matrix[i, j] = intersection / union if union > 0 else 0

    mean_jaccard = (jaccard_matrix.sum() - n_p) / (n_p * (n_p - 1)) if n_p > 1 else 0
    print(f"  {q}: Mean pairwise Jaccard = {mean_jaccard:.3f} "
          f"({'low=diverse' if mean_jaccard < 0.3 else 'moderate' if mean_jaccard < 0.6 else 'high=similar'})")

# Plot Jaccard heatmap for Q1
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for qi, q in enumerate(['Q1', 'Q2', 'Q3']):
    N_BINS = 100
    profiles = {}
    for p in PLAYERS:
        if (p, q) not in sessions:
            continue
        df = sessions[(p, q)]
        n = len(df)
        bin_size = max(1, n // N_BINS)
        bins = []
        for b in range(N_BINS):
            start = b * bin_size
            end = min((b+1) * bin_size, n)
            bins.append(int(df['Struggled'].values[start:end].mean() > 0.5))
        profiles[p] = np.array(bins)

    players_list = sorted(profiles.keys())
    n_p = len(players_list)
    jaccard_matrix = np.zeros((n_p, n_p))
    for i in range(n_p):
        for j in range(n_p):
            a = profiles[players_list[i]]
            b = profiles[players_list[j]]
            intersection = np.sum(a & b)
            union = np.sum(a | b)
            jaccard_matrix[i, j] = intersection / union if union > 0 else 0

    ax = axes[qi]
    sns.heatmap(jaccard_matrix, annot=True, fmt='.2f', cmap='YlOrRd',
                xticklabels=players_list, yticklabels=players_list, ax=ax,
                vmin=0, vmax=1)
    ax.set_title(f'{q}: Player Struggle Similarity (Jaccard)')

plt.tight_layout()
plt.savefig(FIG_DIR / 'L4_player_similarity.png', dpi=150)
plt.close()
print(f"[Fig] L4_player_similarity.png saved.")


# ========================================================================
# SUMMARY: Key Findings & Modeling Implications
# ========================================================================
print("\n" + "="*72)
print("SUMMARY: Key Findings for Modeling Decisions")
print("="*72)

print(f"""
1. DATASET STRUCTURE
   - {len(sessions)} sessions, {len(all_data)} total frames
   - Degenerate sessions: {len(degen)}/{len(summary_df)}
   - Overall struggle rate: {all_data['Struggled'].mean():.1%}

2. EPISODE CHARACTERISTICS
   - Total episodes: {len(ep_df)}
   - Episode length: median={ep_df['length'].median():.0f}, mean={ep_df['length'].mean():.0f}, max={ep_df['length'].max()}
   - This determines window size range for experiments

3. WINDOW LABELING
   - Boundary crossing rates by window size:""")
for ws, res in boundary_results.items():
    print(f"     window={ws:>4}: {res['pct_cross']:.1%} cross boundaries, {res['pct_struggle']:.1%} contain struggle")

print(f"""
4. FEATURE SIGNALS
   - Check L3 figures for which features show discrimination
   - Check temporal dynamics for build-up signals before struggle onset

5. CROSS-PLAYER VARIABILITY
   - Check Jaccard scores: low = LOPO will be challenging, consider per-player reporting
   - Check struggle timing plots for common patterns vs idiosyncratic behaviors
""")

print(f"\nAll figures saved to: {FIG_DIR}/")
print("Done.")
