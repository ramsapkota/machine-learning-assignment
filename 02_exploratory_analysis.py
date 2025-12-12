import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('prepared_data.csv')
df['Date'] = pd.to_datetime(df['Date'])

# Basic statistics
print("Dataset Statistics:")
print(df.describe())
print(f"\nTotal records: {len(df)}")
print(f"Commodities: {df['Commodity'].nunique()}")
print(df['Commodity'].value_counts())

# Figure 1: Price trends over time
plt.figure(figsize=(12, 6))
for commodity in df['Commodity'].unique():
    subset = df[df['Commodity'] == commodity]
    plt.plot(subset['Date'], subset['Average'], label=commodity, alpha=0.7)
plt.xlabel('Date')
plt.ylabel('Average Price (NPR)')
plt.title('Tomato Price Trends (2013-2019)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig1_price_trends.png', dpi=300)
plt.close()

# Figure 2: Temperature vs Price scatter
plt.figure(figsize=(8, 6))
plt.scatter(df['T2M'], df['Average'], alpha=0.3)
plt.xlabel('Temperature (°C)')
plt.ylabel('Average Price (NPR)')
plt.title('Temperature vs Tomato Price')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig2_temp_vs_price.png', dpi=300)
plt.close()

# Figure 3: Monthly price distribution
plt.figure(figsize=(10, 6))
df.boxplot(column='Average', by='Month', figsize=(10, 6))
plt.xlabel('Month')
plt.ylabel('Average Price (NPR)')
plt.title('Monthly Price Distribution')
plt.suptitle('')
plt.tight_layout()
plt.savefig('fig3_monthly_distribution.png', dpi=300)
plt.close()

# Correlation matrix
corr = df[['Average', 'T2M', 'Month', 'lag_1']].corr()
print("\nCorrelation Matrix:")
print(corr)

plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, square=True)
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.savefig('fig4_correlation.png', dpi=300)
plt.close()

print("\nFigures saved successfully")