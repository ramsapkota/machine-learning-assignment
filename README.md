# Vegetable Price Prediction in Nepal Using Machine Learning

**Project:** Predicting Tomato Prices Using Temperature and Seasonal Patterns  
**Author:** Ram Sapkota (Student ID: 250121)  
**Course:** MSc. Data Science and Computational Intelligence  
**Institution:** Softwarica College of IT and E-commerce

---

## Project Overview

This project predicts vegetable prices (Tomato) in Nepal using machine learning models trained on historical price data from Kalimati Market and NASA climate data for Kathmandu district.

**Three regression models were compared:**

1. **Linear Regression** (BEST: R² = 0.8555)
2. Random Forest Regressor
3. Support Vector Regression

---

## Dataset Sources

### 1. Vegetable Prices

- **Source:** Kalimati Market Board / Open Data Nepal
- **Period:** 2013-2021
- **Commodities:** Tomato varieties (Big/Small, Nepali/Indian/Local/Tunnel/Terai)
- **Files:** `vegetable_prices_1.csv`, `vegetable_prices_2.csv`

### 2. Climate Data

- **Source:** NASA POWER Project (Langley Research Center)
- **Period:** 1981-2019
- **Location:** Kathmandu district
- **File:** `district_monthly_climate_data.csv`

---

## System Requirements

**Python 3.7 or higher**

### Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

**Dependencies:**

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

---

## File Structure

### Data Files

| File                                | Description                       |
| ----------------------------------- | --------------------------------- |
| `vegetable_prices_1.csv`            | Raw vegetable prices with headers |
| `vegetable_prices_2.csv`            | Raw vegetable prices continuation |
| `district_monthly_climate_data.csv` | NASA climate data                 |
| `vegetable_prices_consolidated.csv` | Merged vegetable prices           |
| `prepared_data.csv`                 | Final processed dataset           |

### Python Scripts (Sequential Execution)

| Script                          | Purpose                               |
| ------------------------------- | ------------------------------------- |
| `merge_datasets_vegetables.py`  | Merge two vegetable datasets into one |
| `01_data_preparation.py`        | Merge and prepare datasets            |
| `02_exploratory_analysis.py`    | EDA and visualizations                |
| `03_prepare_train_test.py`      | Train-test split and scaling          |
| `04_model_linear_regression.py` | Train Linear Regression               |
| `05_model_random_forest.py`     | Train Random Forest                   |
| `06_model_svr.py`               | Train Support Vector Regression       |
| `07_visualize_results.py`       | Generate result visualizations        |

### Jupyter Notebook

- `vegetable_price_prediction.ipynb` - Complete pipeline in one notebook

### Generated Files

**Model & Data Files:**

- `X_train.npy`, `y_train.npy` - Training data
- `X_test.npy`, `y_test.npy` - Testing data
- `scaler.pkl` - StandardScaler object
- `test_actuals.csv` - Test set dates and actual prices
- `lr_model.pkl`, `rf_model.pkl`, `svr_model.pkl` - Trained models
- `lr_predictions.npy`, `rf_predictions.npy`, `svr_predictions.npy` - Predictions
- `results.csv` - Performance comparison table

**Visualizations:**

- `fig1_price_trends.png` - Price trends over time
- `fig2_temp_vs_price.png` - Temperature vs Price scatter
- `fig3_monthly_distribution.png` - Monthly price boxplot
- `fig4_correlation.png` - Feature correlation heatmap
- `fig5_all_predictions.png` - All models comparison
- `fig6_best_model.png` - Best model predictions
- `fig7_residuals.png` - Residual plot
- `fig8_model_comparison.png` - Performance bar charts

---

## Execution Instructions

### Method 1: Run Individual Scripts (Recommended)

Execute scripts in order to understand the complete pipeline:

```bash
# Step 1: Prepare consolidated vegetable data
python merge_datasets_vegetables.py

# Step 2: Merge and prepare final dataset
python 01_data_preparation.py

# Step 3: Exploratory analysis
python 02_exploratory_analysis.py

# Step 4: Prepare train-test splits
python 03_prepare_train_test.py

# Step 5: Train Linear Regression
python 04_model_linear_regression.py

# Step 6: Train Random Forest
python 05_model_random_forest.py

# Step 7: Train SVR
python 06_model_svr.py

# Step 8: Visualize results
python 07_visualize_results.py
```

### Method 2: Run Complete Jupyter Notebook

1. Open `vegetable_price_prediction.ipynb` in Jupyter Notebook or Google Colab
2. Execute all cells sequentially: `Cell > Run All`

### Method 3: Quick Results Check

If all `.npy` and `.pkl` files are already present:

```bash
python 07_visualize_results.py
```

This generates visualizations without retraining models.

---

## Features Used

### Input Features (3)

1. **T2M:** Temperature at 2 meters (°C) from NASA climate data
2. **Month:** Month of year (1-12) for seasonal patterns
3. **lag_1:** Previous day's average price (price momentum)

### Target Variable

- **Average:** Average daily price of tomato (NPR per Kg)

### Feature Selection Rationale

- Minimal feature set following Occam's Razor principle
- **Temperature:** Direct impact on crop yield (research-backed)
- **Month:** Captures seasonality (harvest cycles, festivals)
- **lag_1:** Price momentum (0.945 correlation with target)

---

## Model Performance Summary

### Dataset Split

- **Training Period:** 2013-06-17 to 2019-04-30 (3,996 samples)
- **Testing Period:** 2019-05-01 to 2019-12-31 (999 samples)

### Results

| Model                 | RMSE     | MAE      | R²         | Time (s)   |
| --------------------- | -------- | -------- | ---------- | ---------- |
| **Linear Regression** | **7.67** | **5.15** | **0.8555** | **0.0046** |
| Random Forest         | 9.52     | 6.79     | 0.7776     | 0.1342     |
| SVR (RBF)             | 8.64     | 5.20     | 0.8167     | 1.2119     |

### Best Model: Linear Regression ✓

- ✅ Lowest prediction error (RMSE = 7.67 NPR)
- ✅ Highest R² score (0.8555 = explains 85.55% of variance)
- ✅ Fastest training time (0.0046 seconds)

---

## Key Findings

1. **Previous day price (lag_1)** is the strongest predictor (95.15% importance)
2. Temperature and month contribute to seasonal patterns
3. **Linear Regression outperforms complex models** (simpler is better)
4. Model successfully predicts price trends 8 months ahead
5. Mean absolute error ~5 NPR on average prices of 20-155 NPR range

---

## Limitations

- ⚠️ Data limited to Kathmandu district (may not generalize to other regions)
- ⚠️ Only tomato varieties analyzed (5 vegetables planned in proposal)
- ⚠️ Climate data aggregated monthly, replicated to daily
- ⚠️ Cannot predict unprecedented events (policy changes, disasters)
- ⚠️ Performance may degrade for predictions beyond 2019

---

## Future Work

1. Extend to other vegetables (Potato, Onion, Cauliflower, Cabbage)
2. Include rainfall and humidity features
3. Add festival calendar markers
4. Test on other districts/markets
5. Implement real-time prediction API
6. Deep learning models (LSTM for time-series)

---

## References

1. Kalimati Fruits and Vegetable Market Development Board
2. NASA POWER Project: https://power.larc.nasa.gov/
3. Open Data Nepal: https://opendatanepal.com
4. Department of Hydrology and Meteorology, Nepal

---

## Contact

**Ram Sapkota**  
📧 Email: 250121@softwarica.edu.np  
🆔 Student ID: 250121  
🏫 Softwarica College of IT and E-commerce

---

## License

This project is submitted as coursework for academic purposes.  
Data sources retain their original licenses.

---

_Last Updated: December 2024_
