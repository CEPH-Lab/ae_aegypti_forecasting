import os
import sys
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('cairo')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.simplefilter(action='ignore', category=FutureWarning)

# ---------------------------------------------------------
# GLOBAL FONT SETTINGS (Myriad Pro)
# ---------------------------------------------------------
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Myriad Pro', 'Arial', 'DejaVu Sans']

# --- 1. REPOSITORY PATH SETUP ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_DIR)

MASTER_FILE = os.path.join(BASE_DIR, 'data', 'processed', 'all_models_master.csv')
BASE_OUTPUT = os.path.join(BASE_DIR, 'visualization')

ACTIVE_MODELS = [
    'sdm', 'sarimax', 'ucm', 'ensemble'
]
CUSTOM_MODEL_ORDER = ACTIVE_MODELS.copy()
LOCATIONS = ['miami', 'maricopa', 'la', 'keywest']
_LOC_FOLDER_MAP = {'miami': 'Miami', 'maricopa': 'Maricopa', 'la': 'LA', 'keywest': 'KeyWest'}

# Active season week boundaries (None = year-round)
VALID_WEEKS = {
    'miami': None,
    'keywest': None,
    'maricopa': set(range(17, 52)),  # Weeks 17 to 51
    'la': set(range(17, 50)),        # Weeks 17 to 49
}


def load_raw_abundance_chronological(location, base_dir, all_weeks):
    """Loads raw abundance aligned to the exact continuous W-SUN date index."""
    folder = _LOC_FOLDER_MAP[location]
    path = os.path.join(base_dir, 'data', 'raw', folder, f'{folder}.Aegypti.csv')
    raw = pd.read_csv(path)
    raw['date'] = pd.to_datetime(raw['date'])
    raw['date'] = raw['date'].dt.to_period('W-SUN').dt.end_time.dt.normalize()
    series = raw.groupby('date')['mosq_per_trap_night'].mean()
    return series.reindex(all_weeks)


def get_oos_spans(all_weeks, valid_weeks_set):
    """Returns a list of (start_idx, width) tuples for contiguous out-of-season winter blocks."""
    if valid_weeks_set is None:
        return []
    is_oos = np.array([d.isocalendar().week not in valid_weeks_set for d in all_weeks], dtype=bool)
    spans = []
    in_span = False
    start = 0
    for idx, flag in enumerate(is_oos):
        if flag and not in_span:
            start = idx
            in_span = True
        elif not flag and in_span:
            spans.append((start, idx - start))
            in_span = False
    if in_span:
        spans.append((start, len(is_oos) - start))
    return spans


def plot_pct_weeks_better_heatmap(df, baseline_model, species_target, save_dir):
    """
    2x2 grid where each sub-heatmap is a location.
    Rows = models (ALL CAPS), Columns = Horizons 1-4, Values = % of weeks with rWIS < 1.0.
    """
    os.makedirs(save_dir, exist_ok=True)
    df = df.copy()
    df['forecast_date'] = df['forecast_date'].dt.to_period('W-SUN').dt.end_time.dt.normalize()

    # 1. Compute weekly rWIS per location, model, horizon, and forecast_date
    weekly_wis = (
        df.groupby(['location', 'model', 'forecast_horizon', 'forecast_date'])['WIS']
        .mean()
        .reset_index()
    )
    baseline_df = (
        weekly_wis[weekly_wis['model'] == baseline_model][['location', 'forecast_horizon', 'forecast_date', 'WIS']]
        .rename(columns={'WIS': 'baseline_WIS'})
    )

    merged = weekly_wis.merge(baseline_df, on=['location', 'forecast_horizon', 'forecast_date'], how='left')
    merged['Relative_WIS'] = merged['WIS'] / (merged['baseline_WIS'] + 1e-5)
    merged = merged[merged['model'].isin(CUSTOM_MODEL_ORDER)].dropna(subset=['Relative_WIS'])

    # 2. Calculate % of weeks where rWIS < 1.0 (blue weeks)
    merged['better_than_baseline'] = merged['Relative_WIS'] < 1.0
    pct_df = (
        merged.groupby(['location', 'model', 'forecast_horizon'])['better_than_baseline']
        .mean()
        .mul(100)
        .reset_index(name='pct_better')
    )

    # 3. Setup 2x2 Grid (one sub-heatmap per location, spacious layout)
    fig, axes = plt.subplots(2, 2, figsize=(18, 16), sharey=True)
    # Red (<50%) to Blue (>50%) so blue consistently means better
    cmap = sns.diverging_palette(15, 240, s=90, l=50, as_cmap=True)
    baseline_label = 'Naive' if baseline_model == 'naive' else 'Seasonal Naive'

    location_labels = {
        'miami':    'Miami-Dade County, FL',
        'maricopa': 'Maricopa County, AZ',
        'la':       'Los Angeles County, CA',
        'keywest':  'Key West, FL',
    }
    horizons = [1, 2, 3, 4]

    for i, loc in enumerate(LOCATIONS):
        row, col = divmod(i, 2)
        ax = axes[row, col]

        subset = (
            pct_df[pct_df['location'] == loc]
            .pivot(index='model', columns='forecast_horizon', values='pct_better')
            .reindex(index=CUSTOM_MODEL_ORDER, columns=horizons)
        )
        subset.index = [m.upper() for m in subset.index]

        # Format annotations with % sign
        annot_labels = subset.applymap(lambda v: f"{v:.1f}%" if pd.notna(v) else "")

        sns.heatmap(
            subset, ax=ax, annot=annot_labels, fmt="",
            annot_kws={'size': 20, 'weight': 'bold'},
            cmap=cmap, center=50, vmin=0, vmax=100, cbar=False
        )
        plt.setp(ax.texts, fontweight = "bold")

        ax.set_title(location_labels.get(loc, loc.upper()), fontweight='bold', fontsize=26, pad=14)
        ax.set_xticklabels([f"{h}" for h in horizons], rotation=0, fontsize=26, fontweight='bold')
        ax.tick_params(axis='y', labelrotation=0, labelsize=26)
        plt.setp(ax.get_yticklabels(), fontweight='bold')
        ax.set_xlabel('Forecast Horizon (Weeks)', fontsize=26, fontweight='bold', labelpad=12)
        ax.set_ylabel('Model' if col == 0 else '', fontsize=26, fontweight='bold', labelpad=12)

    # Spacious padding between Row 1 x-label and Row 2 titles, plus room for top colorbar
    fig.subplots_adjust(left=0.16, right=0.96, bottom=0.07, top=0.84, wspace=0.15, hspace=0.48)

    # Shared horizontal colorbar at the top with bold label on the left
    cbar_ax = fig.add_axes([0.30, 0.92, 0.40, 0.02])
    norm = plt.Normalize(vmin=0, vmax=100)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cbar.ax.tick_params(labelsize=20)
    plt.setp(cbar.ax.get_xticklabels(), fontweight='bold')
    cbar.set_label(
        f'Percentage of weeks better than {baseline_label} model (rWIS < 1.0)',
        fontsize=22, fontweight='bold', labelpad=10
    )
    cbar.ax.xaxis.set_label_position('top')
    save_path = os.path.join(save_dir, f"pct_weeks_better_than_{baseline_model}_{species_target}.pdf")
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.45)
    plt.close()
    print(f"Saved: {save_path}")


# --- 3. PROCESSING ENGINE ---
print("Loading Master Data...")
df = pd.read_csv(MASTER_FILE, low_memory=False)
df['model'] = df['model'].astype(str).str.lower()
df['location'] = df['location'].astype(str).str.lower()
df['species'] = df['species'].astype(str).str.lower()
df['forecast_date'] = pd.to_datetime(df['forecast_date'])

all_needed_models = ACTIVE_MODELS + ['naive', 'seasonal_naive']
df_filtered = df[df['model'].isin(all_needed_models)].copy()

for species_name, species_df in df_filtered.groupby('species'):
    print(f"\nGenerating % Weeks Better Than Naive Heatmap for {species_name}...")
    plot_pct_weeks_better_heatmap(
        species_df,
        baseline_model='naive',
        species_target=species_name,
        save_dir=os.path.join(BASE_OUTPUT, "9_Pct_Weeks_Better_Than_Naive")
    )

    print(f"\nGenerating % Weeks Better Than Seasonal Naive Heatmap for {species_name}...")
    plot_pct_weeks_better_heatmap(
        species_df,
        baseline_model='seasonal_naive',
        species_target=species_name,
        save_dir=os.path.join(BASE_OUTPUT, "10_Pct_Weeks_Better_Than_SNaive")
    )

print("\nAll chronological horizon heatmaps generated.")
