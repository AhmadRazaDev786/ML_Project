# Automobile Price Prediction Model 🚗

This project builds an end-to-end Machine Learning pipeline to predict the **market price** of cars using their physical and technical specifications (such as engine size, horsepower, curb weight, etc.). 

## 📋 Project Workflow & Structure

1. **Data Ingestion**
   - Automatically downloaded the Automobile dataset from Kaggle (`ahmadrazadev/automobile`).
   - Loaded data into a Pandas DataFrame and mapped standard technical columns as headers.

2. **Data Cleaning & Preprocessing**
   - Replaced custom missing value indicators (`?`) with standard `NaN` values.
   - Cleaned the target column (`price`) by dropping null instances.
   - Explicitly converted relevant features into proper numeric datatypes (`normalized-losses`, `bore`, `stroke`, `horsepower`, `peak-rpm`, `price`).

3. **Exploratory Data Analysis (EDA)**
   - Analyzed the distribution of the target variable (`price`).
   - Visualized correlations between target and top features (e.g., `engine-size` vs. `price` and `horsepower` vs. `price`).

4. **Baseline Modeling**
   - Partitioned data into Training (80%) and Testing (20%) sets using a stratified-by-time equivalent approach (`random_state=42`).
   - Built a naive baseline model (predicting the mean) to serve as our evaluation benchmark.

5. **Robust Pipeline Design (Anti-Data Leakage)**
   - Implemented a unified `ColumnTransformer` pipeline.
   - **Numerical columns**: Imputed missing values using the median and normalized features using `StandardScaler`.
   - **Categorical columns**: Handled missing values using most frequent strategy followed by robust `OneHotEncoder(handle_unknown='ignore')`.

6. **Model Selection (5-Fold Cross-Validation)**
   - Evaluated candidate models on training folds using Mean Absolute Error (MAE):
     - **Linear Regression MAE**: ~$1,648.54
     - **Random Forest Regressor MAE**: ~$1,579.47

7. **Final Evaluation**
   - Retrained the winning **Random Forest Regressor** on the entire training dataset and evaluated against unseen test data.
   - Generated Actual vs. Predicted plots and residual distribution charts.

## 📊 Final Performance Metrics

| Metric | Baseline Model | Random Forest Regressor |
| :--- | :--- | :--- |
| **Mean Absolute Error (MAE)** | $7,564.07 | **$1,380.71** |
| **R² Score** | -0.0361 | **0.9685** |

*The model explains approximately **96.85%** of the variance in automobile prices, outperforming the baseline by a margin of over $6,100 in average error per car.*
