import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle
import time

# Load data
X_train = np.load('X_train.npy')
y_train = np.load('y_train.npy')
X_test = np.load('X_test.npy')
y_test = np.load('y_test.npy')

# Train Random Forest
start_time = time.time()
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
train_time = time.time() - start_time

# Predict
y_pred = rf_model.predict(X_test)

# Metrics
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Random Forest Results:")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"R²: {r2:.4f}")
print(f"Training time: {train_time:.4f} seconds")

# Feature importance
feature_names = ['T2M', 'Month', 'lag_1']
importances = rf_model.feature_importances_
print(f"\nFeature Importances:")
for name, imp in zip(feature_names, importances):
    print(f"{name}: {imp:.4f}")

# Save model and predictions
with open('rf_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)
np.save('rf_predictions.npy', y_pred)

# Append to results
results = pd.read_csv('results.csv')
new_row = pd.DataFrame({
    'Model': ['Random Forest'],
    'RMSE': [rmse],
    'MAE': [mae],
    'R2': [r2],
    'Time(s)': [train_time]
})
results = pd.concat([results, new_row], ignore_index=True)
results.to_csv('results.csv', index=False)
print("\nResults appended to results.csv")