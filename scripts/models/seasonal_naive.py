import sys
import os
import numpy as np
import pandas as pd
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_DIR)

from utils.scoring_logic import CDC_QUANTILES_SEQ, calculate_row_metrics

RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROCESSED_DATA_DIR, exist_ok = True)

SPECIES = ["Aegypti"]

LOCATION_CONFIG = {
    "KeyWest" :  {"s" : 52, "valid_weeks" : None},  
    "LA" :       {"s" : 33, "valid_weeks" : list(range(17, 50))}, # Weeks 17 to 49
    "Maricopa" : {"s" : 35, "valid_weeks" : list(range(17, 52))}, # Weeks 17 to 51
    "Miami" :    {"s" : 52, "valid_weeks" : None}
}

def qcol(q: float) -> str:
    return f"q{q:.3f}"

def extract_summary_from_quantiles(qvals: dict):
    pm   = qvals.get("q0.500", np.nan)
    lo80 = qvals.get("q0.100", np.nan)
    up80 = qvals.get("q0.900", np.nan)
    lo95 = qvals.get("q0.025", np.nan)
    up95 = qvals.get("q0.975", np.nan)
    loiqr = qvals.get("q0.250", np.nan)
    upiqr = qvals.get("q0.750", np.nan)
    return pm, lo80, up80, lo95, up95, loiqr, upiqr

# ===========================================
# MODEL: Seasonal Naive with Trajectories
# ============================================

def forecast_snaive(train_y_fixed, future_dates, s, num_sims=10000, quantiles=CDC_QUANTILES_SEQ):
    """
    Fixed-Origin Seasonal Naive Forecast (Calendar Week Aligned)
    Only uses the first 2 years of data. Matches the target forecast date's 
    ISO calendar week to the corresponding calendar week in Year 2.
    """
    # 1. Calculate FIXED standard deviation of seasonal residuals using ONLY Year 1 and Year 2
    residuals = train_y_fixed - train_y_fixed.shift(s)
    sigma = residuals.std(ddof=1)
    
    # Fallback if data has zero variance
    if pd.isna(sigma) or sigma == 0:
        sigma = 0.01

    means = []
    q_mat = []
    
    # 2. Iterate through the actual future forecast dates
    for step_idx, forecast_date in enumerate(future_dates):
        
        # Get the actual calendar week number (1 through 52, sometimes 53)
        target_week = forecast_date.isocalendar().week
        
        # If it happens to be a Leap Week 53, just use Week 52's data
        # since Year 2 might not have had a Week 53
        if target_week == 53:
            target_week = 52
            
        # Filter the frozen training data for that exact week of the year
        # We only look at Year 2 (the final 52 weeks of the frozen data)
        year_2_data = train_y_fixed.iloc[-s:]
        matching_rows = year_2_data[year_2_data.index.isocalendar().week == target_week]
        
        # Pull the point forecast
        # (Using a fallback to modulo math just in case the calendar lookup fails due to missing dates)
        if not matching_rows.empty:
            point_forecast = matching_rows.iloc[-1]
        else:
            point_forecast = year_2_data.iloc[step_idx % s]
        # ------------------------------------

        # 3. Simulate Trajectories using the FIXED sigma
        current_sigma = sigma * np.sqrt(step_idx + 1)
        trajectories = np.random.normal(loc=point_forecast, scale=current_sigma, size=num_sims)
        
        # Floor at 0.0
        point_forecast = max(0.0, point_forecast)
        trajectories = np.maximum(0.0, trajectories)
        
        # 4. Extract quantiles
        step_quantiles = np.quantile(trajectories, quantiles)
        
        means.append(point_forecast)
        q_mat.append(step_quantiles)
        
    means = np.array(means)
    q_mat = np.array(q_mat).T  # Transpose to shape: (len(quantiles), steps)
    
    qdict = {qcol(float(q)): q_mat[i, :] for i, q in enumerate(quantiles)}
    
    return means, qdict, sigma

# ============================================
# MAIN
# ============================================
print(f"\n=== Running Seasonal Naive ===")
for location, config in LOCATION_CONFIG.items():
    for species in SPECIES:
        print(f"\n-> Processing {location} - {species}")

        abund_fp = os.path.join(RAW_DATA_DIR, location, f"{location}.{species}.csv")
        
        if not (os.path.exists(abund_fp)):
            print(f" Missing files for {location}-{species}, skipping.")
            continue
        
        # Load and align data
        abund_df = pd.read_csv(abund_fp)
        abund_df["date"] = pd.to_datetime(abund_df["date"])

        # Linear interpolation to fill missing data
        abund_df = abund_df.set_index("date")
        abund_df.index = abund_df.index.to_period("W-SUN").end_time.normalize()

        full_index = pd.date_range(start=abund_df.index.min(), end=abund_df.index.max(), freq="W-SUN")
        full_df = abund_df.reindex(full_index)

        valid_weeks = config["valid_weeks"]
        if valid_weeks is not None:
            weeks_idx = full_df.index.isocalendar().week
            full_df = full_df[weeks_idx.isin(valid_weeks)]

        iso_years = full_df.index.isocalendar().year
        full_df['mosq_per_trap_night'] = full_df.groupby(iso_years)['mosq_per_trap_night'].transform(lambda x: x.interpolate(method='linear'))

        # Determine dynamic training size
        s = config["s"]
        initial_train_rows = 2 * s

        if len(full_df) < initial_train_rows + 4:
            print(f" Not enough data for {location}. Requires {initial_train_rows + 4} weeks, found {len(full_df)}.")
            continue

        # Freeze the training data to the first 2 seasons
        train_y_fixed = full_df.iloc[:initial_train_rows]["mosq_per_trap_night"]

        all_forecasts = []
        for i in tqdm(range(initial_train_rows, len(full_df) - 3), desc=f"{location}-{species}-SNaive"):
            
            # Slice training and future datasets using row indexes
            train_df = full_df.iloc[:i]
            future_df = full_df.iloc[i : i+4]
            
            train_end_date = train_df.index[-1]
            future_dates = future_df.index.tolist()

            # Running the model
            try:
                pred_mean, qdict, sigma_val = forecast_snaive(
                    train_y_fixed = train_y_fixed, 
                    future_dates = future_dates,
                    s = s,
                    num_sims = 10000, 
                    quantiles = CDC_QUANTILES_SEQ
                )
            except Exception as e:
                continue

            # Output structure
            for step_idx, forecast_date in enumerate(future_dates):
                h = step_idx + 1
                qvals_h = {k: float(v[step_idx]) for k, v in qdict.items()}
                pm, lo80, up80, lo95, up95, loiqr, upiqr = extract_summary_from_quantiles(qvals_h)

                all_forecasts.append({
                    "model": "Seasonal_Naive",
                    "location": location,
                    "species": species,
                    "training_date": train_end_date.date(),
                    "forecast_date": forecast_date.date(),
                    "forecast_horizon": h,
                    "forecasted_abund": float(pred_mean[step_idx]),
                    "observed_abund": float(full_df.loc[forecast_date, "mosq_per_trap_night"]),
                    "lower.80": float(lo80), "upper.80": float(up80),
                    "lower.95": float(lo95), "upper.95": float(up95),
                    "lower.iqr": float(loiqr), "upper.iqr": float(upiqr),
                    **qvals_h,
                    "current_level_used": np.nan, 
                    "seasonality_t": np.nan,
                    "seasonality_t_plus_i": np.nan,
                    "regime": "SNAIVE",
                    "sigma_used": float(sigma_val)
                })

        # Scoring and saving
        forecast_df = pd.DataFrame(all_forecasts)
        print(f"\n Total forecasts for {location}-{species} : {len(forecast_df)}")

        if not forecast_df.empty:
            print(" Calculating WIS and Coverage metrics...")
            scored_df = calculate_row_metrics(forecast_df)
            
            # Save file
            out_fp = os.path.join(PROCESSED_DATA_DIR, f"snaive_{location.lower()}_{species.lower()}_forecast_scored.csv")
            scored_df.to_csv(out_fp, index=False)
            print(f" Saved scored file: {out_fp}")


        # for i in tqdm(date_range, desc=f"{location}-{species}-SNaive"):
        #     train_slice = slice(None, train_end)
        #     # Seasonal naive needs at least 52 weeks of history to predict the next week
        #     if len(train_y_fixed) < 52:
        #         continue

        #     horizons = [1, 2, 3, 4]
        #     future_idx = [train_end + pd.Timedelta(weeks=h) for h in horizons]

        #     if any(d not in full_df.index for d in future_idx):
        #         continue

        #     # Running the model
        #     try:
        #         pred_mean, qdict, sigma_val = forecast_fixed_snaive(
        #             train_y_fixed = train_y_fixed, 
        #             initial_train_end = initial_train_end, 
        #             future_idx = future_idx,
        #             num_sims = 10000, 
        #             quantiles = CDC_QUANTILES_SEQ
        #         )
        #     except Exception as e:
        #         # Should not fail, but handled just in case
        #         continue

        #     # Output structure (matching SARIMAX perfectly)
        #     for step_idx, (h, forecast_date) in enumerate(zip(horizons, future_idx)):
        #         qvals_h = {k: float(v[step_idx]) for k, v in qdict.items()}
        #         pm, lo80, up80, lo95, up95, loiqr, upiqr = extract_summary_from_quantiles(qvals_h)

        #         all_forecasts.append({
        #             "model": "Seasonal_Naive",
        #             "location": location,
        #             "species": species,
        #             "training_date": train_end.date(),
        #             "forecast_date": forecast_date.date(),
        #             "forecast_horizon": h,
        #             "forecasted_abund": float(pred_mean[step_idx]),
        #             "observed_abund": float(full_df.loc[forecast_date, "mosq_per_trap_night"]),
        #             "lower.80": float(lo80), "upper.80": float(up80),
        #             "lower.95": float(lo95), "upper.95": float(up95),
        #             "lower.iqr": float(loiqr), "upper.iqr": float(upiqr),
        #             **qvals_h,
        #             "current_level_used": np.nan, 
        #             "seasonality_t": np.nan,
        #             "seasonality_t_plus_i": np.nan,
        #             "regime": "SNAIVE",
        #             "sigma_used": float(sigma_val)
        #         })

        # # Scoring and saving
        # forecast_df = pd.DataFrame(all_forecasts)
        # print(f"\n Total forecasts for {location}-{species} : {len(forecast_df)}")

        # if not forecast_df.empty:
        #     print(" Calculating WIS and Coverage metrics...")
        #     scored_df = calculate_row_metrics(forecast_df)
            
        #     # Save file
        #     out_fp = os.path.join(PROCESSED_DATA_DIR, f"snaive_{location.lower()}_{species.lower()}_forecast_scored.csv")
        #     scored_df.to_csv(out_fp, index=False)
        #     print(f" Saved scored file: {out_fp}")

