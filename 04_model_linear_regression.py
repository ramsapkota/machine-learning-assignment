import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle
import time

# Load data
X_train = np.load('X_train.npy')
y_train = np.load('y_train.npy')
X_test = np.load('X_test.npy')
y_test = np.load('y_test.npy')

# Train Linear Regression
start_time = time.time()
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
train_time = time.time() - start_time

# Predict
y_pred = lr_model.predict(X_test)

# Metrics
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Linear Regression Results:")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"R²: {r2:.4f}")
print(f"Training time: {train_time:.4f} seconds")

# Save model and predictions
with open('lr_model.pkl', 'wb') as f:
    pickle.dump(lr_model, f)
np.save('lr_predictions.npy', y_pred)

# Save results
results = pd.DataFrame({
    'Model': ['Linear Regression'],
    'RMSE': [rmse],
    'MAE': [mae],
    'R2': [r2],
    'Time(s)': [train_time]
})
results.to_csv('results.csv', index=False)
print("\nResults saved to results.csv")