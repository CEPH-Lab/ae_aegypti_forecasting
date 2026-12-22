# Mosquito Abundance Forecasting - *Aedes aegypti*

Probabilistic short-term forecasting of *Aedes aegypti* mosquito abundance (mosquitoes per trap night) across four US locations: **Miami**, **Key West**, **Los Angeles**, and **Maricopa**. Models produce weekly quantile forecasts at 1-4 week horizons, evaluated with WIS (and its decomposition), sMAPE, and interval coverage.

## Table of Contents

1. [Project structure](#project-structure)

2. [Data](#data)

3. [Running the pipeline](#running-the-pipeline)

   * [Step 1 - Naive model](#step-1---naive-model)

   * [Step 2 - Seasonal naive model](#step-2---seasonal-naive-model)

   * [Step 3 - Scrape NOAA weather data](#step-3---scrape-noaa-weather-data)

   * [Step 4 - Lagged SARIMAX models](#step-4---lagged-sarimax-models)

   * [Step 5 - SARIMAX lag score tabulation](#step-5---sarimax-lag-score-tabulation)

   * [Step 6 - Lagged UCM models](#step-6---lagged-ucm-models)

   * [Step 7 - UCM lag score tabulation](#step-7---ucm-lag-score-tabulation)

   * [Step 8 - SDM models](#step-8---sdm-models)

   * [Step 9 - SDM score comparison](#step-9---sdm-score-comparison)

   * [Step 10 - Select best models and build ensemble](#step-10---select-best-models-and-build-ensemble)

   * [Step 11 - Overall score tabulation](#step-11---overall-score-tabulation)

   * [Step 12 - WIS component decomposition](#step-12---wis-component-decomposition)

   * [Step 13 - Visualization](#step-13---visualization)

4. [Optional residual diagnostics](#optional-residual-diagnostics)

5. [Output files at a glance](#output-files-at-a-glance)

6. [Scoring metrics](#scoring-metrics)

7. [Dependencies](#dependencies)

8. [Citation](#citation)

## Project structure

```
mosq_aegypti_forecasting/
│
├── data/
│   ├── raw/                                  # Original input data (never modified)
│   │   ├── KeyWest/
│   │   ├── LA/
│   │   ├── Maricopa/
│   │   └── Miami/
│   │       ├── <Location>.Aegypti.csv        # Mosquito counts (date, mosq_per_trap_night)
│   │       └── weekly_weather_<Location>.csv # Scraped NOAA temperature & precipitation
│   ├── processed/                            # Scored forecast CSVs for every model
│   │   ├── sarimax_lags/                     # All lagged SARIMAX candidate runs
│   │   ├── sdm_models/                       # All SDM candidate runs
│   │   ├── ucm_lags/                         # All lagged UCM candidate runs
│   │   ├── <model>_<location>_aegypti_forecast_scored.csv
│   │   └── all_models_master.csv             # Combined master file (all best models + ensemble)
│   └── scores/                               # Aggregated evaluation and comparison tables
│       ├── sarimax_lags/                     # SARIMAX lag selection tables
│       ├── sdm_best/                         # SDM model selection tables
│       ├── ucm_lags/                         # UCM lag selection tables
│       ├── wis_components/                   # WIS decomposition tables
│       └── <location>_aegypti_comparison.csv # Final per-location comparison tables
│
├── scripts/
│   ├── models/
│   │   ├── naive_model.py                    # Step 1: Naive baseline
│   │   ├── seasonal_naive.py                 # Step 2: Seasonal naive baseline
│   │   ├── lagged_sarimax.py                 # Step 4: Lagged SARIMAX candidates
│   │   ├── lagged_ucm.py                     # Step 6: Lagged UCM candidates
│   │   ├── sdm_model.py                      # Step 8: SDM candidates
│   │   ├── best_sarimax_model.py             # Step 10: Copy/select best SARIMAX per location
│   │   ├── best_ucm_model.py                 # Step 10: Copy/select best UCM per location
│   │   ├── best_sdm.py                       # Step 10: Copy/select best SDM per location
│   │   ├── ensemble_models.py                # Step 10: Build ensemble & all_models_master.csv
│   │   ├── sarimax_model_errors.py           # Optional: SARIMAX residual diagnostics
│   │   ├── ucm_model_errors.py               # Optional: UCM residual diagnostics
│   │   └── sdm_model_errors.py               # Optional: SDM residual diagnostics
│   ├── weather_data_scripts/
│   │   └── noaa_weather_scrape.py            # Step 3: Scrape NOAA weather data
│   ├── score_comparison/
│   │   ├── sarimax_lag_score_tabulation.py   # Step 5: Compare SARIMAX lag combinations
│   │   ├── ucm_lag_score_tabulation.py       # Step 7: Compare UCM lag combinations
│   │   ├── sdm_score_comparison.py           # Step 9: Compare SDM variants
│   │   ├── all_models_score_tabulation.py    # Step 11: Overall model comparison tables
│   │   └── wis_components.py                 # Step 12: WIS component decomposition
│   └── visualization/                        # Step 13: Plotting scripts
│
├── rtrend_tools/                             # Core forecasting library
├── toolbox/                                  # Shared utilities
├── utils/                                    # Scoring logic and helpers
├── visualization/                            # All generated figures (PDF + PNG)
├── .gitattributes
├── .gitignore
├── README.md
└── setup.py

```

## Data

Raw data lives in `data/raw/<Location>/`. **Do not edit files in `data/raw/`.**

| File pattern | Contents | 
| ----- | ----- | 
| `<Location>.Aegypti.csv` | Weekly mosquito counts per trap - columns: `date`, `mosq_per_trap_night` | 
| `weekly_weather_<Location>.csv` | Weekly temperature and precipitation (generated in Step 3 and used as exogenous variables by SARIMAX and UCM) | 

Data spans:

* **KeyWest:** 2010 - 2020 (all weeks, s = 52)

* **LA:** 2018 - 2021 (active season: weeks 17 - 49, s = 33)

* **Maricopa:** 2014 - 2021 (active season: weeks 17 - 51, s = 35)

* **Miami:** 2017 - 2024 (all weeks, s = 52)

Time series are pre-processed inside each model script (ISO week alignment, active-season filtering where applicable, and linear interpolation).

## Running the pipeline

Run all scripts from the **repository root** so that relative paths resolve correctly.

```
Step 1 (Naive) -> Step 2 (Seasonal Naive) -> Step 3 (Weather)
-> Step 4-5 (SARIMAX lags & selection)
-> Step 6-7 (UCM lags & selection)
-> Step 8-9 (SDM variants & selection)
-> Step 10 (Best model selection & Ensemble)
-> Step 11 (Overall scores) -> Step 12 (WIS components) -> Step 13 (Visualization)

```

### Step 1 - Naive model

**Script:** `scripts/models/naive_model.py`

Generates the naive baseline quantile forecasts across all locations and scores them directly.

```
python scripts/models/naive_model.py

```

**Output:** `data/processed/naive_<location>_aegypti_forecast_scored.csv`

### Step 2 - Seasonal naive model

**Script:** `scripts/models/seasonal_naive.py`

Generates the seasonal naive baseline quantile forecasts across all locations and scores them directly.

```
python scripts/models/seasonal_naive.py

```

**Output:** `data/processed/snaive_<location>_aegypti_forecast_scored.csv`

### Step 3 - Scrape NOAA weather data

**Script:** `scripts/weather_data_scripts/noaa_weather_scrape.py`

Scrapes and aggregates weekly temperature and precipitation data from NOAA for each location. This must be run before SARIMAX and UCM.

```
python scripts/weather_data_scripts/noaa_weather_scrape.py

```

**Output:** `data/raw/<Location>/weekly_weather_<Location>.csv`

### Step 4 - Lagged SARIMAX models

**Script:** `scripts/models/lagged_sarimax.py`

Fits SARIMAX models across candidate weather lag combinations for each location using temperature and precipitation as exogenous variables (substituting 5-year averages for future forecast dates).

```
python scripts/models/lagged_sarimax.py

```

**Output:** `data/processed/sarimax_lags/`

### Step 5 - SARIMAX lag score tabulation

**Script:** `scripts/score_comparison/sarimax_lag_score_tabulation.py`

Evaluates and tabulates the scores of all lagged SARIMAX runs to identify the best weather lag combination for each location.

```
python scripts/score_comparison/sarimax_lag_score_tabulation.py

```

**Output:** `data/scores/sarimax_lags/`

### Step 6 - Lagged UCM models

**Script:** `scripts/models/lagged_ucm.py`

Fits state-space Unobserved Components Models (local level + location-specific seasonal component + exogenous weather variables) across candidate weather lag combinations for each location.

```
python scripts/models/lagged_ucm.py

```

**Output:** `data/processed/ucm_lags/`

### Step 7 - UCM lag score tabulation

**Script:** `scripts/score_comparison/ucm_lag_score_tabulation.py`

Evaluates and tabulates the scores of all lagged UCM runs to identify the best weather lag combination for each location.

```
python scripts/score_comparison/ucm_lag_score_tabulation.py

```

**Output:** `data/scores/ucm_lags/`

### Step 8 - SDM models

**Script:** `scripts/models/sdm_model.py`

Applies Seasonal Decomposition Modeling (classical additive decomposition on log-transformed abundance) across candidate model variants for each location.

```
python scripts/models/sdm_model.py

```

**Output:** `data/processed/sdm_models/`

### Step 9 - SDM score comparison

**Script:** `scripts/score_comparison/sdm_score_comparison.py`

Compares the candidate SDM variants to identify the best-performing SDM specification for each location.

```
python scripts/score_comparison/sdm_score_comparison.py

```

**Output:** `data/scores/sdm_best/`

### Step 10 - Select best models and build ensemble

Using the best lag combinations and model variants identified in Steps 5, 7, and 9, update the selected configurations inside `best_sarimax_model.py`, `best_ucm_model.py`, and `best_sdm.py`. Running these scripts extracts only the best model files from their respective subfolders (`sarimax_lags/`, `ucm_lags/`, `sdm_models/`) and saves them into `data/processed/`.

```
python scripts/models/best_sarimax_model.py
python scripts/models/best_ucm_model.py
python scripts/models/best_sdm.py

```

**Outputs:**

* `data/processed/sarimax_<location>_aegypti_forecast_scored.csv`

* `data/processed/ucm_<location>_aegypti_forecast_scored.csv`

* `data/processed/sdm_<location>_aegypti_forecast_scored.csv`

Next, run the ensemble script to combine the selected models (computing mean quantiles across the active models, excluding baselines), score the ensemble, and consolidate all models into a single master CSV:

```
python scripts/models/ensemble_models.py

```

**Output:** `data/processed/all_models_master.csv`

### Step 11 - Overall score tabulation

**Script:** `scripts/score_comparison/all_models_score_tabulation.py`

Reads `data/processed/all_models_master.csv` and builds per-location summary comparison tables across all best models, baselines, and forecast horizons (H1-H4).

```
python scripts/score_comparison/all_models_score_tabulation.py

```

**Output:** `data/scores/<location>_aegypti_comparison.csv`

### Step 12 - WIS component decomposition

**Script:** `scripts/score_comparison/wis_components.py`

Decomposes the Weighted Interval Score (WIS) into its three additive components (dispersion, overprediction, and underprediction) across all locations, models, and horizons following the `scoringutils` standard.

```
python scripts/score_comparison/wis_components.py

```

**Output:** `data/scores/wis_components/`

### Step 13 - Visualization

**Scripts:** `scripts/visualization/`

Run the plotting scripts inside `scripts/visualization/` to generate all heatmaps, weekly abundance/rWIS figures, and forecast plots from `data/processed/all_models_master.csv`. All rendered figures (PDF and PNG) are saved to the top-level `visualization/` directory.

```
python scripts/visualization/<script_name>.py

```

**Output:** `visualization/`

## Optional residual diagnostics

In-sample residual diagnostic plots (residuals over time, histogram + KDE vs. normal curve, normal Q-Q plot, and ACF correlogram) can be generated for the individual statistical models:

```
python scripts/models/sarimax_model_errors.py
python scripts/models/ucm_model_errors.py
python scripts/models/sdm_model_errors.py

```

Diagnostic plots are saved to `visualization/sarimax_diagnostics/`, `visualization/ucm_diagnostics/`, and `visualization/sdm_diagnostics/`.

## Output files at a glance

| Path | Created by | Contents | 
| ----- | ----- | ----- | 
| `data/raw/<Location>/weekly_weather_<Location>.csv` | Step 3 | Scraped NOAA weekly weather data | 
| `data/processed/naive_<loc>_aegypti_forecast_scored.csv` | Step 1 | Scored naive baseline forecasts | 
| `data/processed/snaive_<loc>_aegypti_forecast_scored.csv` | Step 2 | Scored seasonal naive baseline forecasts | 
| `data/processed/sarimax_lags/` | Step 4 | Candidate lagged SARIMAX forecasts | 
| `data/scores/sarimax_lags/` | Step 5 | SARIMAX lag comparison tables | 
| `data/processed/ucm_lags/` | Step 6 | Candidate lagged UCM forecasts | 
| `data/scores/ucm_lags/` | Step 7 | UCM lag comparison tables | 
| `data/processed/sdm_models/` | Step 8 | Candidate SDM forecasts | 
| `data/scores/sdm_best/` | Step 9 | SDM variant comparison tables | 
| `data/processed/{sarimax,ucm,sdm}_<loc>_aegypti_forecast_scored.csv` | Step 10 | Best selected model forecasts per location | 
| `data/processed/all_models_master.csv` | Step 10 | All best models, baselines, and ensemble in one file | 
| `data/scores/<loc>_aegypti_comparison.csv` | Step 11 | Final per-location score comparison tables | 
| `data/scores/wis_components/` | Step 12 | Decomposed WIS component tables | 
| `visualization/` | Step 13 | All generated figures (PDF + PNG) | 

## Scoring metrics

Scoring logic lives in `utils/`. Three main metrics are computed for every forecast row:

* **WIS (Weighted Interval Score):** Evaluates the full predictive distribution across 101 quantile levels (50 symmetric central prediction intervals plus the median) following the `scoringutils` standard, such that `WIS = Dispersion + Overprediction + Underprediction`.

* **sMAPE (Symmetric Mean Absolute Percentage Error):** Measures point-forecast accuracy based on the predictive median.

* **Coverage:** Binary indicators for whether the observed value falls within the 50%, 80%, 90%, and 95% prediction intervals (`cov_50`, `cov_80`, `cov_90`, `cov_95`).

## Dependencies

**Standard libraries:**

```
numpy
pandas
scipy
statsmodels
matplotlib
seaborn
tqdm

```

**Internal packages** (install once in development mode from the repository root so all scripts can import `rtrend_tools` and `toolbox`):

```
pip install -e .

```

## Citation

If you use this work, please cite the following paper:

Bhosekar, U., Ventura, P. C., Hill, M. D., Kummer, A. G., Mhade, S., Chitturi, J., Vasquez, C., Mutebi, J.-P., Townsend, J., Litvinova, M., Wilke, A. B. B., & Ajelli, M. (2026). Short-term forecasts of Aedes aegypti relative abundance to enhance mosquito control situational awareness. *bioRxiv*. https://doi.org/10.64898/2026.07.03.736030
