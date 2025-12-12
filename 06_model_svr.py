import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle
import time

# Load data
X_train = np.load('X_train.npy')
y_train = np.load('y_train.npy')
X_test = np.load('X_test.npy')
y_test = np.load('y_test.npy')

# Train SVR
start_time = time.time()
svr_model = SVR(kernel='rbf', C=100, gamma='scale')
svr_model.fit(X_train, y_train)
train_time = time.time() - start_time

# Predict
y_pred = svr_model.predict(X_test)

# Metrics
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Support Vector Regression Results:")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"R²: {r2:.4f}")
print(f"Training time: {train_time:.4f} seconds")

# Save model and predictions
with open('svr_model.pkl', 'wb') as f:
    pickle.dump(svr_model, f)
np.save('svr_predictions.npy', y_pred)

# Append to results
results = pd.read_csv('results.csv')
new_row = pd.DataFrame({
    'Model': ['SVR (RBF)'],
    'RMSE': [rmse],
    'MAE': [mae],
    'R2': [r2],
    'Time(s)': [train_time]
})
results = pd.concat([results, new_row], ignore_index=True)
results.to_csv('results.csv', index=False)
print("\nResults appended to results.csv")
print("\nFinal Comparison:")
print(results.to_string(index=False))