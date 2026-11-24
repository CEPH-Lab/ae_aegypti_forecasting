import sys
import os
import numpy as np
import pandas as pd
import scipy.stats
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_DIR)

from utils.scoring_logic import CDC_QUANTILES_SEQ, calculate_row_metrics

RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

SPECIES = ["Aegypti"]

LOCATION_CONFIG = {
    "KeyWest":  {"s": 52, "valid_weeks": None},
    "LA":       {"s": 33, "valid_weeks": list(range(17, 50))}, # Weeks 17 to 49
    "Maricopa": {"s": 35, "valid_weeks": list(range(17, 52))}, # Weeks 17 to 51
    "Miami":    {"s": 52, "valid_weeks": None}
}

def qcol(q: float) -> str:
    return f"q{q:.3f}"

def extract_summary_from_quantiles(qvals: dict):
    pm    = qvals.get("q0.500", np.nan)
    lo80  = qvals.get("q0.100", np.nan)
    up80  = qvals.get("q0.900", np.nan)
    lo95  = qvals.get("q0.025", np.nan)
    up95  = qvals.get("q0.975", np.nan)
    loiqr = qvals.get("q0.250", np.nan)
    upiqr = qvals.get("q0.750", np.nan)
    return pm, lo80, up80, lo95, up95, loiqr, upiqr

# ============================================
# MODEL: Original rtrend_tools Naive Methodology
# ============================================
def forecast_naive_original(
    train_y, past_diff_sr, nweeks_fore=4, num_sims=1000,
    fit_normal=True, seed=10, quantiles=CDC_QUANTILES_SEQ
):
    """
    Core forecasting logic extracted from naive_model.py:
    Samples absolute step sizes from a half-normal (or empirical) distribution,
    applies random +/- signs, takes the cumulative sum from the last observed value,
    and truncates negatives at 0.
    """
    stdev = past_diff_sr.std()
    if pd.isna(stdev) or stdev == 0:
        stdev = 0.01

    if fit_normal:
        max_z = 3.0
        diff_values = np.arange(start=0.0, stop=max_z * stdev, step=1.0)
        if len(diff_values) == 0:
            diff_values = np.array([0.0])
        pred_dist = pd.Series(
            scipy.stats.norm.pdf(diff_values, loc=0.0, scale=stdev),
            index=diff_values,
        )
        pred_dist /= pred_dist.sum()
    else:
        pred_dist = pd.Series(1.0, index=past_diff_sr.values)
        pred_dist /= len(pred_dist)

    rng = np.random.default_rng(seed=seed)
    start_value = max(0.0, float(train_y.iloc[-1]))

    # Sample absolute differences and random +/- 1 signs
    diff_ensemble = rng.choice(
        pred_dist.index, replace=True,
        size=(num_sims, nweeks_fore),
        p=pred_dist.values
    )
    signal_mask = 2 * rng.integers(2, size=(num_sims, nweeks_fore)) - 1

    # Cumulative random walk trajectories, floored at 0
    fore_array = (diff_ensemble * signal_mask).cumsum(axis=1) + start_value
    fore_array[fore_array < 0] = 0.0

    # Extract quantiles per horizon: shape (len(quantiles), nweeks_fore)
    q_mat = np.quantile(fore_array, quantiles, axis=0)
    qdict = {qcol(float(q)): q_mat[i, :] for i, q in enumerate(quantiles)}
    medians = qdict[qcol(0.500)]

    return medians, qdict, stdev

# ============================================
# MAIN
# ============================================
print("\n=== Running Naive (Original Methodology, Unified Pipeline) ===")
for location, config in LOCATION_CONFIG.items():
    for species in SPECIES:
        print(f"\n-> Processing {location} | {species}")

        abund_fp = os.path.join(RAW_DATA_DIR, location, f"{location}.{species}.csv")
        if not os.path.exists(abund_fp):
            print(f" Missing files for {location}-{species}, skipping.")
            continue

        # Load and align data
        abund_df = pd.read_csv(abund_fp)
        abund_df["date"] = pd.to_datetime(abund_df["date"])
        abund_df = abund_df.set_index("date")
        abund_df.index = abund_df.index.to_period("W-SUN").end_time.normalize()

        full_index = pd.date_range(start=abund_df.index.min(), end=abund_df.index.max(), freq="W-SUN")
        full_df = abund_df.reindex(full_index)

        # 1. Filter out winter weeks FIRST
        valid_weeks = config["valid_weeks"]
        if valid_weeks is not None:
            weeks_idx = full_df.index.isocalendar().week
            full_df = full_df[weeks_idx.isin(valid_weeks)]

        # 2. Interpolate strictly within each ISO year (with edge-week fills)
        iso_years = full_df.index.isocalendar().year
        full_df['mosq_per_trap_night'] = (
            full_df.groupby(iso_years)['mosq_per_trap_night']
            .transform(lambda x: x.interpolate(method='linear').bfill().ffill())
        )

        # 3. Pre-calculate within-year absolute differences (avoids winter-gap shocks)
        diff_sr = (
            full_df.groupby(iso_years)['mosq_per_trap_night']
            .diff().abs().dropna()
        )

        s = config["s"]
        initial_train_rows = 2 * s

        if len(full_df) < initial_train_rows + 4:
            print(f" Not enough data for {location}. Requires {initial_train_rows+4} weeks, found {len(full_df)}.")
            continue

        all_forecasts = []
        for i in tqdm(range(initial_train_rows, len(full_df) - 3), desc=f"{location}-{species}-Naive"):
            train_df = full_df.iloc[:i]
            future_df = full_df.iloc[i : i + 4]

            train_y = train_df["mosq_per_trap_night"]
            train_end_date = train_df.index[-1]
            future_dates = future_df.index.tolist()

            past_diff_sr = diff_sr.loc[:train_end_date]

            try:
                pred_med, qdict, sigma_val = forecast_naive_original(
                    train_y=train_y,
                    past_diff_sr=past_diff_sr,
                    nweeks_fore=4,
                    num_sims=1000,
                    fit_normal=True,
                    seed=10 + train_end_date.toordinal(),
                    quantiles=CDC_QUANTILES_SEQ
                )
            except Exception:
                continue

            for step_idx, forecast_date in enumerate(future_dates):
                h = step_idx + 1
                qvals_h = {k: float(v[step_idx]) for k, v in qdict.items()}
                pm, lo80, up80, lo95, up95, loiqr, upiqr = extract_summary_from_quantiles(qvals_h)

                all_forecasts.append({
                    "model": "NAIVE",
                    "location": location,
                    "species": species,
                    "training_date": train_end_date.date(),
                    "forecast_date": forecast_date.date(),
                    "forecast_horizon": h,
                    "forecasted_abund": float(pm),
                    "observed_abund": float(full_df.loc[forecast_date, "mosq_per_trap_night"]),
                    "lower.80": float(lo80), "upper.80": float(up80),
                    "lower.95": float(lo95), "upper.95": float(up95),
                    "lower.iqr": float(loiqr), "upper.iqr": float(upiqr),
                    **qvals_h,
                    "current_level_used": float(train_y.iloc[-1]),
                    "seasonality_t": np.nan,
                    "seasonality_t_plus_i": np.nan,
                    "regime": "NAIVE",
                    "sigma_used": float(sigma_val)
                })

        forecast_df = pd.DataFrame(all_forecasts)
        print(f"\n Total forecasts for {location}-{species} : {len(forecast_df)}")

        if not forecast_df.empty:
            print(" Calculating WIS and Coverage metrics...")
            scored_df = calculate_row_metrics(forecast_df)

            out_fp = os.path.join(PROCESSED_DATA_DIR, f"newnaive_{location.lower()}_{species.lower()}_forecast_scored.csv")
            scored_df.to_csv(out_fp, index=False)
            print(f" Saved scored file: {out_fp}")