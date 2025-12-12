import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load test data and predictions
test_actuals = pd.read_csv('test_actuals.csv')
test_actuals['Date'] = pd.to_datetime(test_actuals['Date'])
y_test = np.load('y_test.npy')
lr_pred = np.load('lr_predictions.npy')
rf_pred = np.load('rf_predictions.npy')
svr_pred = np.load('svr_predictions.npy')

# Figure 5: Actual vs Predicted (all models)
plt.figure(figsize=(14, 6))
plt.plot(test_actuals['Date'], y_test, label='Actual', linewidth=2, color='black')
plt.plot(test_actuals['Date'], lr_pred, label='Linear Regression', alpha=0.7)
plt.plot(test_actuals['Date'], rf_pred, label='Random Forest', alpha=0.7)
plt.plot(test_actuals['Date'], svr_pred, label='SVR', alpha=0.7)
plt.xlabel('Date')
plt.ylabel('Average Price (NPR)')
plt.title('Actual vs Predicted Tomato Prices (May-Dec 2019)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig5_all_predictions.png', dpi=300)
plt.close()

# Figure 6: Best model only (Linear Regression)
plt.figure(figsize=(14, 6))
plt.plot(test_actuals['Date'], y_test, label='Actual', linewidth=2, marker='o', markersize=3)
plt.plot(test_actuals['Date'], lr_pred, label='Predicted (Linear Regression)', linewidth=2, marker='s', markersize=3)
plt.xlabel('Date')
plt.ylabel('Average Price (NPR)')
plt.title('Linear Regression: Actual vs Predicted Prices')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig6_best_model.png', dpi=300)
plt.close()

# Figure 7: Residuals plot
residuals = y_test - lr_pred
plt.figure(figsize=(10, 6))
plt.scatter(lr_pred, residuals, alpha=0.5)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Price (NPR)')
plt.ylabel('Residuals (NPR)')
plt.title('Residual Plot - Linear Regression')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig7_residuals.png', dpi=300)
plt.close()

# Figure 8: Model comparison bar chart
results = pd.read_csv('results.csv')
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].bar(results['Model'], results['RMSE'], color=['green', 'blue', 'orange'])
axes[0].set_ylabel('RMSE')
axes[0].set_title('Root Mean Squared Error (Lower is Better)')
axes[0].tick_params(axis='x', rotation=15)

axes[1].bar(results['Model'], results['R2'], color=['green', 'blue', 'orange'])
axes[1].set_ylabel('R²')
axes[1].set_title('R² Score (Higher is Better)')
axes[1].tick_params(axis='x', rotation=15)

axes[2].bar(results['Model'], results['Time(s)'], color=['green', 'blue', 'orange'])
axes[2].set_ylabel('Time (seconds)')
axes[2].set_title('Training Time')
axes[2].tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.savefig('fig8_model_comparison.png', dpi=300)
plt.close()

print("Visualizations saved:")
print("- fig5_all_predictions.png")
print("- fig6_best_model.png")
print("- fig7_residuals.png")
print("- fig8_model_comparison.png")