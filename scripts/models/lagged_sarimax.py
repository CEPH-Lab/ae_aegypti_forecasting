import sys
import os
import itertools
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
LAG_OUTPUT_DIR = os.path.join(PROCESSED_DATA_DIR, "sarimax_lags")
os.makedirs(LAG_OUTPUT_DIR, exist_ok=True)

# ============================================
# CONFIG
# ============================================
SPECIES = ["Aegypti"]
ARIMA_ORDER = (1, 1, 2)
LAGS = [0, 1, 2, 3]

LOCATION_CONFIG = {
#    "KeyWest":  {"s": 52, "valid_weeks": None},
#    "LA":       {"s": 33, "valid_weeks": list(range(17, 50))},
#    "Maricopa": {"s": 35, "valid_weeks": list(range(17, 52))},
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
# MODEL: LOG-NORMAL SARIMAX
# ============================================
def forecast_arima(train_y, train_exog, future_exog, order, seasonal_order, steps=4, quantiles=CDC_QUANTILES_SEQ):
    model = sm.tsa.SARIMAX(train_y, exog=train_exog, order=order, seasonal_order=seasonal_order)
    result = model.fit(disp=False)
    fc = result.get_forecast(steps=steps, exog=future_exog)

    # Predictions in log-space
    mean_log = fc.predicted_mean.to_numpy()
    se_log = fc.se_mean.to_numpy()

    # Quantiles in log-space
    z = norm.ppf(np.asarray(quantiles))
    q_mat_log = mean_log.reshape(1, -1) + z.reshape(-1, 1) * se_log.reshape(1, -1)

    # Inverse transform back to original space
    q_mat = np.expm1(q_mat_log)
    mean_orig = np.expm1(mean_log)

    # Floor at 0.0
    mean_orig = np.maximum(0.0, mean_orig)
    q_mat = np.maximum(0.0, q_mat)

    qdict = {qcol(float(q)): q_mat[i, :] for i, q in enumerate(quantiles)}
    pred_mean = pd.Series(mean_orig, index=fc.predicted_mean.index)
    sigma_used = result.params.get('sigma2', np.nan)

    return pred_mean, qdict, sigma_used

# ============================================
# MAIN
# ============================================
print(f"\n=== Running Lagged SARIMAX {ARIMA_ORDER} (16 Lag Combinations) ===")
print(f"Saving outputs to: {LAG_OUTPUT_DIR}")

lag_combinations = list(itertools.product(LAGS, LAGS))

for location, config in LOCATION_CONFIG.items():
    for species in SPECIES:
        print(f"\n-> Processing {location} | {species}")

        abund_fp   = os.path.join(RAW_DATA_DIR, location, f"{location}.{species}.csv")
        weather_fp = os.path.join(RAW_DATA_DIR, location, f"weekly_weather_{location}.csv")

        if not (os.path.exists(abund_fp) and os.path.exists(weather_fp)):
            print(f" Missing files for {location}-{species}, skipping.")
            continue

        # 1. Load abundance and align to W-SUN
        abund_df = pd.read_csv(abund_fp)
        abund_df["date"] = pd.to_datetime(abund_df["date"])
        abund_df = abund_df.set_index("date")
        abund_df.index = abund_df.index.to_period("W-SUN").end_time.normalize()

        full_index = pd.date_range(start=abund_df.index.min(), end=abund_df.index.max(), freq="W-SUN")
        full_df = abund_df.reindex(full_index)

        # Filter out winter weeks FIRST
        valid_weeks = config["valid_weeks"]
        if valid_weeks is not None:
            weeks_idx = full_df.index.isocalendar().week
            full_df = full_df[weeks_idx.isin(valid_weeks)]

        # Group by ISO year and interpolate strictly within each active season
        iso_years = full_df.index.isocalendar().year
        full_df["mosq_per_trap_night"] = (
            full_df.groupby(iso_years)["mosq_per_trap_night"]
            .transform(lambda x: x.interpolate(method="linear").bfill().ffill())
        )

        # 2. Load weather on a continuous 52-week calendar and pre-compute all lags BEFORE merging
        weather_df = pd.read_csv(weather_fp)
        weather_df["week_end"] = pd.to_datetime(weather_df["week_end"])

        weather_actual = weather_df[
            ["week_end", "weekly_avg_temperature", "sum_precipitation", "avg_temp_5yr", "sum_precip_5yr"]
        ].rename(
            columns={
                "week_end": "date",
                "weekly_avg_temperature": "actual_temp",
                "sum_precipitation": "actual_precip"
            }
        ).set_index("date")
        weather_actual.index = weather_actual.index.to_period("W-SUN").end_time.normalize()

        # Reindex weather to a continuous weekly grid so .shift(L) always shifts by exact calendar weeks
        w_full_index = pd.date_range(start=weather_actual.index.min(), end=weather_actual.index.max(), freq="W-SUN")
        weather_actual = weather_actual.reindex(w_full_index)

        # Fill missing actual weather with 5-year averages prior to lagging
        weather_actual["actual_temp"] = weather_actual["actual_temp"].fillna(weather_actual["avg_temp_5yr"])
        weather_actual["actual_precip"] = weather_actual["actual_precip"].fillna(weather_actual["sum_precip_5yr"])

        # Pre-compute lagged columns for both actuals and 5-year averages
        for L in LAGS:
            weather_actual[f"actual_temp_lag{L}"]   = weather_actual["actual_temp"].shift(L)
            weather_actual[f"avg_temp_5yr_lag{L}"]  = weather_actual["avg_temp_5yr"].shift(L)
            weather_actual[f"actual_precip_lag{L}"] = weather_actual["actual_precip"].shift(L)
            weather_actual[f"sum_precip_5yr_lag{L}"] = weather_actual["sum_precip_5yr"].shift(L)

        # Merge pre-lagged weather onto the filtered abundance dataframe
        full_df = full_df.merge(weather_actual, left_index=True, right_index=True, how="left")

        # Dynamic training size
        s = config["s"]
        seasonal_order = (1, 0, 0, s)
        initial_train_rows = 2 * s

        if len(full_df) < initial_train_rows + 4:
            print(f" Not enough data for {location}. Requires {initial_train_rows + 4} weeks, found {len(full_df)}.")
            continue

        # 3. Loop through all 16 (temp_lag, precip_lag) combinations
        for t_lag, p_lag in lag_combinations:
            model_name = f"SARIMAX_T{t_lag}_P{p_lag}"
            t_act_col = f"actual_temp_lag{t_lag}"
            t_avg_col = f"avg_temp_5yr_lag{t_lag}"
            p_act_col = f"actual_precip_lag{p_lag}"
            p_avg_col = f"sum_precip_5yr_lag{p_lag}"

            all_forecasts = []

            for i in tqdm(
                range(initial_train_rows, len(full_df) - 3),
                desc=f"{location}-{model_name}"
            ):
                train_df = full_df.iloc[:i]
                future_df = full_df.iloc[i : i + 4]

                train_end_date = train_df.index[-1]
                future_dates = future_df.index.tolist()

                raw_train_y = train_df["mosq_per_trap_night"]
                train_y = np.log1p(raw_train_y)

                # Training exogenous variables (lagged actuals)
                train_exog = train_df[[t_act_col, p_act_col]].dropna()
                train_exog.columns = ["temp_exog", "precip_exog"]

                train_common_idx = train_y.index.intersection(train_exog.index)
                train_y_use = train_y.loc[train_common_idx]
                train_exog_use = train_exog.loc[train_common_idx]

                if len(train_y_use) < 20:
                    continue

                # Build future_exog without look-ahead bias:
                # Use lagged actual if (forecast_date - lag) <= train_end_date, else lagged 5yr avg
                future_rows = []
                for f_date in future_dates:
                    use_actual_t = (f_date - pd.Timedelta(weeks=t_lag)) <= train_end_date
                    use_actual_p = (f_date - pd.Timedelta(weeks=p_lag)) <= train_end_date

                    t_val = future_df.loc[f_date, t_act_col if use_actual_t else t_avg_col]
                    p_val = future_df.loc[f_date, p_act_col if use_actual_p else p_avg_col]
                    future_rows.append({"temp_exog": t_val, "precip_exog": p_val})

                future_exog = pd.DataFrame(future_rows, index=future_dates)

                if future_exog.isna().any().any():
                    continue

                # Run SARIMAX
                try:
                    pred_mean, qdict, sigma_val = forecast_arima(
                        train_y_use, train_exog_use, future_exog,
                        order=ARIMA_ORDER, seasonal_order=seasonal_order,
                        steps=4, quantiles=CDC_QUANTILES_SEQ
                    )
                except Exception:
                    continue

                # Assemble results
                for step_idx, forecast_date in enumerate(future_dates):
                    h = step_idx + 1
                    qvals_h = {k: float(v[step_idx]) for k, v in qdict.items()}
                    pm, lo80, up80, lo95, up95, loiqr, upiqr = extract_summary_from_quantiles(qvals_h)

                    all_forecasts.append({
                        "model": model_name,
                        "location": location,
                        "species": species,
                        "temp_lag": t_lag,
                        "precip_lag": p_lag,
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
                        "regime": f"T{t_lag}_P{p_lag}",
                        "sigma_used": float(sigma_val)
                    })

            # Score and save each lag combination
            forecast_df = pd.DataFrame(all_forecasts)
            if not forecast_df.empty:
                scored_df = calculate_row_metrics(forecast_df)
                out_fp = os.path.join(
                    LAG_OUTPUT_DIR,
                    f"sarimax_t{t_lag}_p{p_lag}_{location.lower()}_{species.lower()}_forecast_scored.csv"
                )
                scored_df.to_csv(out_fp, index=False)
                print(f" Saved {model_name} ({len(scored_df)} rows) -> {out_fp}")