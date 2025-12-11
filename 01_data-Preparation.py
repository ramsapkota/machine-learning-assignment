import pandas as pd
import numpy as np

# Read datasets
df_veg = pd.read_csv('vegetable_prices_consolidated.csv')
df_climate = pd.read_csv('district_monthly_climate_data.csv')

# Filter Kathmandu climate data
df_climate = df_climate[df_climate['DISTRICT'] == 'Kathmandu'].copy()

# Parse dates
df_veg['Date'] = pd.to_datetime(df_veg['Date'])
df_climate['DATE'] = pd.to_datetime(df_climate['DATE'])

# Keep only T2M from climate
df_climate = df_climate[['DATE', 'YEAR', 'MONTH', 'T2M']]

# Replicate monthly T2M to daily
df_climate['days_in_month'] = df_climate['DATE'].dt.days_in_month
daily_climate = df_climate.loc[df_climate.index.repeat(df_climate['days_in_month'])].copy()
daily_climate['day'] = daily_climate.groupby(['YEAR', 'MONTH']).cumcount() + 1
daily_climate['Date'] = pd.to_datetime(
    daily_climate['YEAR'].astype(str) + '-' + 
    daily_climate['MONTH'].astype(str) + '-' + 
    daily_climate['day'].astype(str)
)
daily_climate = daily_climate[['Date', 'T2M']]

# Filter Tomato only
df_veg = df_veg[df_veg['Commodity'].str.contains('Tomato', case=False, na=False)].copy()

# Keep only relevant columns
df_veg = df_veg[['Date', 'Commodity', 'Average']]

# Merge
df_merged = pd.merge(df_veg, daily_climate, on='Date', how='inner')

# Filter 2013-2019
df_merged = df_merged[(df_merged['Date'] >= '2013-01-01') & (df_merged['Date'] <= '2019-12-31')]

# Add Month feature
df_merged['Month'] = df_merged['Date'].dt.month

# Sort by date and commodity
df_merged = df_merged.sort_values(['Commodity', 'Date']).reset_index(drop=True)

# Add lag_1 (previous day price) per commodity
df_merged['lag_1'] = df_merged.groupby('Commodity')['Average'].shift(1)

# Drop rows with missing lag
df_merged = df_merged.dropna(subset=['lag_1'])

# Save
df_merged.to_csv('prepared_data.csv', index=False)

print(f"Total rows: {len(df_merged)}")
print(f"Date range: {df_merged['Date'].min()} to {df_merged['Date'].max()}")
print(f"Commodities: {df_merged['Commodity'].unique()}")
print(f"\nFirst 5 rows:")
print(df_merged.head())
print(f"\nMissing values:")
print(df_merged.isnull().sum())