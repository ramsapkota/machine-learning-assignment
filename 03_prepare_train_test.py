import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle

df = pd.read_csv('prepared_data.csv')
df['Date'] = pd.to_datetime(df['Date'])

# Sort chronologically
df = df.sort_values('Date').reset_index(drop=True)

# 80/20 split (chronological)
split_idx = int(len(df) * 0.8)
train = df.iloc[:split_idx].copy()
test = df.iloc[split_idx:].copy()

print(f"Train set: {len(train)} rows ({train['Date'].min()} to {train['Date'].max()})")
print(f"Test set: {len(test)} rows ({test['Date'].min()} to {test['Date'].max()})")

# Separate features and target
X_train = train[['T2M', 'Month', 'lag_1']].values
y_train = train['Average'].values
X_test = test[['T2M', 'Month', 'lag_1']].values
y_test = test['Average'].values

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save splits
np.save('X_train.npy', X_train_scaled)
np.save('y_train.npy', y_train)
np.save('X_test.npy', X_test_scaled)
np.save('y_test.npy', y_test)

# Save scaler and test dates for later visualization
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
test[['Date', 'Average']].to_csv('test_actuals.csv', index=False)

print(f"\nTrain X shape: {X_train_scaled.shape}")
print(f"Train y shape: {y_train.shape}")
print(f"Test X shape: {X_test_scaled.shape}")
print(f"Test y shape: {y_test.shape}")
print("\nFiles saved: X_train.npy, y_train.npy, X_test.npy, y_test.npy, scaler.pkl, test_actuals.csv")