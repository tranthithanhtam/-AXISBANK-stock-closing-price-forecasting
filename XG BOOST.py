import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score # THÊM MỚI: import r2_score
import matplotlib.pyplot as plt

# --- Helper Function for MAPE ---
def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    # Ensure no division by zero
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

# --- Load and Prepare Data ---
file_path = r"C:\Users\Dell\Downloads\AXISBANK.csv"
try:
    df = pd.read_csv(file_path)
except FileNotFoundError:
    print(f"Error: File {file_path} not found. Please ensure the file path is correct.")
    exit()

# --- Preprocess Data ---
df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y', errors='coerce')
df.dropna(subset=['Date'], inplace=True)
df.set_index('Date', inplace=True)
df.sort_index(inplace=True)

df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
df['Next_Close'] = df['Close'].shift(-1)

# Prepare the final dataset for the model
model_features = ['Close']
data_for_model = df[model_features + ['Next_Close']].copy()
data_for_model.dropna(inplace=True)

if data_for_model.empty or len(data_for_model) < 2:
    print("Error: Not enough data after dropping NaN to train the model.")
    exit()

X = data_for_model[model_features]
y = data_for_model['Next_Close']

# --- Split data into training and testing sets ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

if X_train.empty or X_test.empty:
    print("Error: Training or testing set is empty after split. Check data size.")
    exit()

# --- Train the XGBoost model on the training set ---
print("\nTraining XGBoost model...")
model_eval = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)
model_eval.fit(X_train, y_train)
print("Model training completed.")

# --- Predict on the test set ---
y_pred_test = model_eval.predict(X_test)
y_pred_test_series = pd.Series(y_pred_test, index=y_test.index)

# ===================================================================
# --- ĐÁNH GIÁ MÔ HÌNH TRÊN TẬP TEST (Đã cập nhật) ---
# ===================================================================
print("\n--- XGBoost Model Evaluation on Test Set ---")

# 1. Tính các chỉ số lỗi cơ bản
mae = mean_absolute_error(y_test, y_pred_test)
mse = mean_squared_error(y_test, y_pred_test)
rmse = np.sqrt(mse)
mape = mean_absolute_percentage_error(y_test, y_pred_test)
print(f"Mean Absolute Error (MAE):             {mae:.4f}")
print(f"Root Mean Squared Error (RMSE):        {rmse:.4f}")
print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")

# 2. THÊM MỚI: Tính R-squared (R²)
r2 = r2_score(y_test, y_pred_test)
print(f"R-squared (R²):                        {r2:.4f}")

# 3. THÊM MỚI: Tính MASE (Mean Absolute Scaled Error)
# Đầu tiên, tính mẫu số từ tập train: sai số trung bình của dự báo ngây thơ
train_actuals = y_train.values
naive_error_train = np.mean(np.abs(train_actuals[1:] - train_actuals[:-1]))
# Sau đó, tính MASE trên tập test
mase = mae / naive_error_train if naive_error_train > 0 else float('nan')
print(f"Mean Absolute Scaled Error (MASE):     {mase:.4f}")
print("------------------------------------------")

# --- Plotting ---
plt.figure(figsize=(14, 7))
plt.plot(y_test.index, y_test, label='Actual Next Day Close', color='blue', alpha=0.7)
plt.plot(y_test.index, y_pred_test_series, label='Predicted Next Day Close (XGBoost)', color='red', linestyle='--', alpha=0.7)
plt.title('Stock Price Prediction with XGBoost: Actual vs. Predicted (Test Set)')
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# --- Retrain XGBoost model on all available data for final prediction ---
print("\nRetraining model on full dataset for final prediction...")
model_final = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=400,
    learning_rate=0.005,
    max_depth=4,
    random_state=42
)
model_final.fit(X, y)
print("Final model retrained.")

# --- Prepare data for the next day's prediction ---
last_actual_close_value = df['Close'].iloc[-1]

if pd.isna(last_actual_close_value):
    print("\nWarning: 'Close' value of the very last day in the CSV is NaN.")
    print("Cannot make a prediction for the next day. Please check the input data.")
    exit()

last_day_features_df_for_prediction = pd.DataFrame([[last_actual_close_value]], columns=model_features)
predicted_for_tomorrow = model_final.predict(last_day_features_df_for_prediction)

last_date_in_data = df.index[-1]
print(f"\n--- XGBoost Prediction for the Day After {last_date_in_data.strftime('%Y-%m-%d')} ---")
print(f"Last available Close Price (on {last_date_in_data.strftime('%Y-%m-%d')}): {last_actual_close_value:.2f}")
print(f">>> XGBoost Predicted Close Price for the next trading day: {predicted_for_tomorrow[0]:.2f}")