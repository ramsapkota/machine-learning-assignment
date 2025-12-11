import pandas as pd

# Read files
df1 = pd.read_csv('vegetable_prices_1.csv')
df2 = pd.read_csv('vegetable_prices_2.csv', header=None, 
                  names=['Commodity', 'Date', 'Unit', 'Minimum', 'Maximum', 'Average'])

# Normalize dates to YYYY-MM-DD
df1['Date'] = pd.to_datetime(df1['Date']).dt.strftime('%Y-%m-%d')
df2['Date'] = pd.to_datetime(df2['Date'], format='mixed').dt.strftime('%Y-%m-%d')

# Drop SN from df1, concatenate, recreate SN
df1 = df1.drop(columns=['SN'])
merged = pd.concat([df1, df2], ignore_index=True)
merged.insert(0, 'SN', range(len(merged)))

# Save
merged.to_csv('vegetable_prices_consolidated.csv', index=False)