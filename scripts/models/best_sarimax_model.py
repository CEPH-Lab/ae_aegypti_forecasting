import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAG_DIR = os.path.join(BASE_DIR, "data", "processed", "sarimax_lags")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

# Set the winning (temp_lag, precip_lag) for each location based on your terminal output
BEST_LAGS = {
    "keywest":  (1, 1),  # <-- update with Key West's best lag
    "la":       (0, 2),
    "maricopa": (0, 3),
    "miami":    (0, 2),
}

for loc, (t_lag, p_lag) in BEST_LAGS.items():
    src_fp = os.path.join(LAG_DIR, f"sarimax_t{t_lag}_p{p_lag}_{loc}_aegypti_forecast_scored.csv")
    dst_fp = os.path.join(PROCESSED_DIR, f"sarimax_{loc}_aegypti_forecast_scored.csv")

    if not os.path.exists(src_fp):
        print(f"Missing file: {src_fp}")
        continue

    df = pd.read_csv(src_fp)

    # Standardize model name and schema to match what the ensemble script expects
    df["model"] = "SARIMAX"
    df["regime"] = f"SARIMAX_T{t_lag}_P{p_lag}"  # preserves lag info for reference
    df = df.drop(columns=["temp_lag", "precip_lag"], errors="ignore")

    df.to_csv(dst_fp, index=False)
    print(f"Promoted {loc.upper()} (T{t_lag}_P{p_lag}) -> {dst_fp}")