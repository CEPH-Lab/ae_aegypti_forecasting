import pandas as pd
import os

# Path to your master file
MASTER_CSV = "data/processed/all_models_master.csv"
df = pd.read_csv(MASTER_CSV)

# KEYWEST
df_keywest = df[df['location'].str.lower() == 'keywest']

# Extract unique forecast dates for each model type
keywest_dates_snaive = set(df_keywest[df_keywest['model'] == 'Seasonal_Naive']['forecast_date'])
keywest_dates_naive = set(df_keywest[df_keywest['model'] == 'NAIVE']['forecast_date'])
# dates_loess = set(df_keywest[df_keywest['model'] == 'SEASONAL_n1']['forecast_date'])

# Find the exact dates that Seasonal_Naive generated, but the others skipped
missing_in_naive = sorted(list(keywest_dates_snaive - keywest_dates_naive))
# missing_in_loess = sorted(list(keywest_dates_snaive - dates_loess))

print(f"--- MISSING IN NAIVE (KEYWEST) ---")
print(f"Total dropped forecast dates: {len(missing_in_naive)}")
for d in missing_in_naive:
    print(f" - {d}")


# LA 
df_la = df[df['location'].str.lower() == 'la']

# Extract unique forecast dates for each model type
la_dates_snaive = set(df_la[df_la['model'] == 'Seasonal_Naive']['forecast_date'])
la_dates_naive = set(df_la[df_la['model'] == 'NAIVE']['forecast_date'])
# dates_loess = set(df_la[df_la['model'] == 'SEASONAL_n1']['forecast_date'])

# Find the exact dates that Seasonal_Naive generated, but the others skipped
missing_in_naive = sorted(list(la_dates_snaive - la_dates_naive))
# missing_in_loess = sorted(list(la_dates_snaive - dates_loess))

print(f"--- MISSING IN NAIVE (LA) ---")
print(f"Total dropped forecast dates: {len(missing_in_naive)}")
for d in missing_in_naive:
    print(f" - {d}")



# MARICOPA 
df_maricopa = df[df['location'].str.lower() == 'maricopa']

# Extract unique forecast dates for each model type
maricopa_dates_snaive = set(df_maricopa[df_maricopa['model'] == 'Seasonal_Naive']['forecast_date'])
maricopa_dates_naive = set(df_maricopa[df_maricopa['model'] == 'NAIVE']['forecast_date'])
# dates_loess = set(df_maricopa[df_maricopa['model'] == 'SEASONAL_n1']['forecast_date'])

# Find the exact dates that Seasonal_Naive generated, but the others skipped
missing_in_naive = sorted(list(maricopa_dates_snaive - maricopa_dates_naive))
# missing_in_loess = sorted(list(maricopa_dates_snaive - dates_loess))

print(f"--- MISSING IN NAIVE (MARICOPA) ---")
print(f"Total dropped forecast dates: {len(missing_in_naive)}")
for d in missing_in_naive:
    print(f" - {d}")


# MIAMI 
df_miami = df[df['location'].str.lower() == 'miami']

# Extract unique forecast dates for each model type
miami_dates_snaive = set(df_miami[df_miami['model'] == 'Seasonal_Naive']['forecast_date'])
miami_dates_naive = set(df_miami[df_miami['model'] == 'NAIVE']['forecast_date'])
# dates_loess = set(df_miami[df_miami['model'] == 'SEASONAL_n1']['forecast_date'])

# Find the exact dates that Seasonal_Naive generated, but the others skipped
missing_in_naive = sorted(list(miami_dates_snaive - miami_dates_naive))
# missing_in_loess = sorted(list(miami_dates_snaive - dates_loess))

print(f"--- MISSING IN NAIVE (MIAMI) ---")
print(f"Total dropped forecast dates: {len(missing_in_naive)}")
for d in missing_in_naive:
    print(f" - {d}")


