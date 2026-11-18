import sys
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import warnings
from statsmodels.tools.sm_exceptions import ConvergenceWarning
warnings.simplefilter('ignore', ConvergenceWarning)
from tqdm import tqdm
from scipy.stats import norm

# ============================================
# PATH SETUP
# ============================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_DIR)

# Import the scoring logic
from utils.scoring_logic import CDC_QUANTILES_SEQ, calculate_row_metrics

RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

# ============================================
# CONFIG
# ============================================

SPECIES = ["Aegypti"]

ARIMA_ORDER = (1, 1, 2)
LOCATION_CONFIG = {
   "KeyWest" :  {"s" : 52, "valid_weeks" : None},  
    "LA" :       {"s" : 33, "valid_weeks" : list(range(17, 50))}, 
    "Maricopa" : {"s" : 35, "valid_weeks" : list(range(17, 52))}, 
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
# MODEL
# ============================================

### LOG NORMAL SARIMAX
def forecast_arima(train_y, train_exog, future_exog, order, seasonal_order, steps=4, quantiles=CDC_QUANTILES_SEQ):
    model = sm.tsa.SARIMAX(train_y, exog=train_exog, order=order, seasonal_order=seasonal_order)
    result = model.fit(disp=False)
    fc = result.get_forecast(steps=steps, exog=future_exog)
    
    # These are in log-space
    mean_log = fc.predicted_mean.to_numpy()
    se_log = fc.se_mean.to_numpy()
    
    # Calculate quantiles in log-space
    z = norm.ppf(np.asarray(quantiles))
    q_mat_log = mean_log.reshape(1, -1) + z.reshape(-1, 1) * se_log.reshape(1, -1)
    
    # Inverse transform (expm1) back to the original space
    q_mat = np.expm1(q_mat_log)
    
    # For a lognormal distribution, the expected value (mean) is exp(mu + sigma^2 / 2)
    # If you prefer the median instead of the mean, use np.expm1(mean_log)
    mean_orig = np.expm1(mean_log)
    
    # Ensuring no negative values just in case
    mean_orig = np.maximum(0.0, mean_orig)
    q_mat = np.maximum(0.0, q_mat)
    
    qdict = {qcol(float(q)): q_mat[i, :] for i, q in enumerate(quantiles)}
    pred_mean = pd.Series(mean_orig, index=fc.predicted_mean.index)
    
    # Extracting variance for the master schema (this will be the log-space variance)
    sigma_used = result.params.get('sigma2', np.nan)
    
    return pred_mean, qdict, sigma_used


# ============================================
# MAIN
# ============================================
print(f"\n=== Running ARIMA {ARIMA_ORDER} ===")
for location, config in LOCATION_CONFIG.items():
    for species in SPECIES:
        print(f"\n -> Processing {location} - {species}")

        abund_fp   = os.path.join(RAW_DATA_DIR, location, f"{location}.{species}.csv")
        weather_fp = os.path.join(RAW_DATA_DIR, location, f"weekly_weather_{location}.csv")
        
        if not (os.path.exists(abund_fp) and os.path.exists(weather_fp)):
            print(f" Missing files for {location}-{species}, skipping.")
            continue

        # Load and align data
        abund_df = pd.read_csv(abund_fp)
        weather_df = pd.read_csv(weather_fp)

        abund_df["date"] = pd.to_datetime(abund_df["date"])
        weather_df["week_end"] = pd.to_datetime(weather_df["week_end"])

        # Linear interpolation to fill missing data
        abund_df = abund_df.set_index("date")
        abund_df.index = abund_df.index.to_period("W-SUN").end_time.normalize()

        full_index = pd.date_range(start=abund_df.index.min(), end=abund_df.index.max(), freq="W-SUN")
        full_df = abund_df.reindex(full_index)

        # 1. Filter out the winter weeks FIRST
        valid_weeks = config["valid_weeks"]
        if valid_weeks is not None:
            weeks_idx = full_df.index.isocalendar().week
            full_df = full_df[weeks_idx.isin(valid_weeks)]

        # 2. Group by ISO year and interpolate strictly WITHIN each year's active season boundary
        iso_years = full_df.index.isocalendar().year
        full_df['mosq_per_trap_night'] = full_df.groupby(iso_years)['mosq_per_trap_night'].transform(lambda x: x.interpolate(method='linear'))

        # Merge weather with truth data
        weather_actual = weather_df[["week_end", "weekly_avg_temperature", "sum_precipitation", "avg_temp_5yr", "sum_precip_5yr"]].rename(
            columns={"week_end": "date", "weekly_avg_temperature": "actual_temp", "sum_precipitation": "actual_precip"}
        ).set_index("date")
        weather_actual.index = weather_actual.index.to_period("W-SUN").end_time.normalize()

        full_df = full_df.merge(weather_actual, left_index=True, right_index=True, how="left")

        weeks_idx = full_df.index.isocalendar().week

        full_df["actual_temp"] = full_df["actual_temp"].fillna(full_df["avg_temp_5yr"])
        full_df["actual_precip"] = full_df["actual_precip"].fillna(full_df["sum_precip_5yr"])

        # Determining dynamic training size
        s = config["s"]
        seasonal_order = (1, 0, 0, s)
        initial_train_rows = 2 * s

        if len(full_df) < initial_train_rows + 4:
            print(f" Not enough data for {location}. Requires {initial_train_rows+4} weeks, found {len(full_df)}.")
            continue

        # ---------------------------
        # Forecasting loop (Row-Based Slicing)
        # ---------------------------
        all_forecasts = []
        for i in tqdm(range(initial_train_rows, len(full_df) - 3), desc=f"{location}-{species}-ARIMA"):
            
            # Slice training and future datasets using row indexes
            train_df = full_df.iloc[:i]
            future_df = full_df.iloc[i : i+4]
            
            train_end_date = train_df.index[-1]
            future_dates = future_df.index.tolist()

            raw_train_y = train_df["mosq_per_trap_night"]
            train_y = np.log1p(raw_train_y) #

            train_exog = train_df[["actual_temp", "actual_precip"]].dropna()

            train_common_idx = train_y.index.intersection(train_exog.index)
            train_y_use = train_y.loc[train_common_idx]
            train_exog_use = train_exog.loc[train_common_idx]

            if len(train_y_use) < 20: 
                continue

            future_exog = future_df[["avg_temp_5yr", "sum_precip_5yr"]].copy()
            future_exog.columns = ["actual_temp", "actual_precip"]

            # Running the model
            try:
                pred_mean, qdict, sigma_val = forecast_arima(
                    train_y_use, train_exog_use, future_exog, 
                    order=ARIMA_ORDER, seasonal_order=seasonal_order, 
                    steps=4, quantiles=CDC_QUANTILES_SEQ
                )
            except Exception as e:
                # SARIMAX occasionally fails to converge on highly volatile slices
                continue

            # Output structure
            for step_idx, forecast_date in enumerate(future_dates):
                h = step_idx + 1
                qvals_h = {k: float(v[step_idx]) for k, v in qdict.items()}
                pm, lo80, up80, lo95, up95, loiqr, upiqr = extract_summary_from_quantiles(qvals_h)

                all_forecasts.append({
                    "model": "SSARIMAX",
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
                    "current_level_used": np.nan, 
                    "seasonality_t": np.nan,
                    "seasonality_t_plus_i": np.nan,
                    "regime": "SSARIMAX",
                    "sigma_used": float(sigma_val)
                })

        # Scoring and saving
        forecast_df = pd.DataFrame(all_forecasts)
        print(f"\n Total forecasts for {location}-{species} : {len(forecast_df)}")

        if not forecast_df.empty:
            print(" Calculating WIS and Coverage metrics...")
            scored_df = calculate_row_metrics(forecast_df)
            
            # Save file
            out_fp = os.path.join(PROCESSED_DATA_DIR, f"ssarimax_{location.lower()}_{species.lower()}_forecast_scored.csv")
            scored_df.to_csv(out_fp, index=False)
            print(f" Saved scored file: {out_fp}")