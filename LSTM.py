import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score # THÊM MỚI: import r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# --- 1. Tải và Tiền xử lý Dữ liệu ---
file_path = r"C:/Users/Dell/Downloads/AXISBANK.csv"

try:
    try:
        data = pd.read_csv(file_path)
    except UnicodeDecodeError:
        try:
            data = pd.read_csv(file_path, encoding='latin1')
        except UnicodeDecodeError:
            data = pd.read_csv(file_path, encoding='cp1252')

    if 'Date' not in data.columns:
        raise KeyError("Error: 'Date' column not found.")
    data['Date'] = pd.to_datetime(data['Date'], format='%m/%d/%Y', errors='coerce')
    data.dropna(subset=['Date'], inplace=True)
    data.sort_values('Date', inplace=True)

    if 'Close' not in data.columns:
        raise KeyError("Error: 'Close' column not found.")
    close_prices_series = data['Close'].copy()
    close_prices_series = pd.to_numeric(close_prices_series, errors='coerce')
    close_prices_series.dropna(inplace=True)

    if close_prices_series.empty:
        raise ValueError("No valid close price data after processing.")

    prices_values = close_prices_series.values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_prices = scaler.fit_transform(prices_values)

except FileNotFoundError:
    print(f"Error: File not found at '{file_path}'")
    exit()
except KeyError as ke:
    print(f"Column error: {ke}")
    exit()
except ValueError as ve:
    print(f"Value error: {ve}")
    exit()
except Exception as e:
    print(f"An unidentified error occurred while loading data: {e}")
    exit()

# --- 2. Tạo Chuỗi Đầu Vào và Đầu Ra (Sequences) ---
def create_sequences(data, time_step=60):
    X, y = [], []
    for i in range(len(data) - time_step - 1):
        a = data[i:(i + time_step), 0]
        X.append(a)
        y.append(data[i + time_step, 0])
    return np.array(X), np.array(y)

time_step = 60
X, y = create_sequences(scaled_prices, time_step)
X = np.reshape(X, (X.shape[0], X.shape[1], 1))

# --- 3. Chia Dữ liệu Train/Test (theo thời gian) ---
training_size = int(len(X) * 0.80)
X_train, X_test = X[0:training_size], X[training_size:len(X)]
y_train, y_test = y[0:training_size], y[training_size:len(y)]

test_dates_original_index = data.index[training_size + time_step + 1 : training_size + time_step + 1 + len(y_test)]

print(f"Training data shape: {X_train.shape}, Target shape: {y_train.shape}")
print(f"Test data shape: {X_test.shape}, Target shape: {y_test.shape}")
print(f"Number of dates in test plot: {len(test_dates_original_index)}")

if len(X_train) == 0 or len(X_test) == 0:
    print("Error: Training or test set is empty. Time_step might be too large or data too small.")
    exit()

# --- 4. Xây dựng Mô hình LSTM ---
model = Sequential()
model.add(LSTM(units=100, return_sequences=True, input_shape=(time_step, 1)))
model.add(Dropout(0.2))
model.add(LSTM(units=100, return_sequences=True))
model.add(Dropout(0.2))
model.add(LSTM(units=50))
model.add(Dropout(0.2))
model.add(Dense(units=1))
model.compile(optimizer='adam', loss='mean_squared_error')
model.summary()

# --- 5. Huấn luyện Mô hình ---
early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

print("\nStarting LSTM model training...")
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=32,
    callbacks=[early_stopping],
    verbose=1
)
print("Training complete.\n")

# ===================================================================
# --- 6. DỰ BÁO TRÊN TẬP TEST VÀ ĐÁNH GIÁ (Đã cập nhật) ---
# ===================================================================
predicted_prices_scaled = model.predict(X_test)
predicted_prices = scaler.inverse_transform(predicted_prices_scaled)
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

# --- Tính toán các chỉ số lỗi ---
rmse = np.sqrt(mean_squared_error(y_test_actual, predicted_prices))
mae = mean_absolute_error(y_test_actual, predicted_prices)
r2 = r2_score(y_test_actual, predicted_prices) # THÊM MỚI

# --- Tính MAPE ---
def calculate_mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    if np.sum(mask) == 0: return 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
mape = calculate_mape(y_test_actual, predicted_prices)

# --- THÊM MỚI: Tính MASE ---
# Lấy lại dữ liệu train gốc (chưa scaled) để tính mẫu số MASE
y_train_actual = scaler.inverse_transform(y_train.reshape(-1, 1))
naive_error_train = np.mean(np.abs(y_train_actual[1:] - y_train_actual[:-1]))
mase = mae / naive_error_train if naive_error_train > 0 else float('nan')

# --- SỬA ĐỔI: In kết quả đã cập nhật ---
print(f"\n--- LSTM Forecast Evaluation Metrics ---")
print(f"Root Mean Squared Error (RMSE):        {rmse:.4f}")
print(f"Mean Absolute Error (MAE):             {mae:.4f}")
print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
print(f"R-squared (R²):                        {r2:.4f}")
print(f"Mean Absolute Scaled Error (MASE):     {mase:.4f}")
print("------------------------------------------")

# --- 7. Trực quan hóa Kết quả ---
if len(test_dates_original_index) != len(y_test_actual):
    print(f"Warning: Length mismatch between test dates ({len(test_dates_original_index)}) and test actual prices ({len(y_test_actual)})!")
    min_len = min(len(test_dates_original_index), len(y_test_actual))
    test_dates_to_plot = test_dates_original_index.iloc[:min_len]
    y_test_actual_to_plot = y_test_actual[:min_len]
    predicted_prices_to_plot = predicted_prices[:min_len]
else:
    test_dates_to_plot = test_dates_original_index
    y_test_actual_to_plot = y_test_actual
    predicted_prices_to_plot = predicted_prices

plt.figure(figsize=(14, 7))
plt.plot(test_dates_to_plot, y_test_actual_to_plot, color='blue', label='Actual Price')
plt.plot(test_dates_to_plot, predicted_prices_to_plot, color='red', linestyle='--', label='Predicted Price')

plt.title('AXISBANK Stock Close Price Forecast with LSTM')
plt.xlabel('Date')
plt.ylabel('Close Price')

plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%d-%m-%Y'))
plt.gca().xaxis.set_major_locator(mdates.AutoDateLocator(minticks=8, maxticks=15))
plt.xticks(rotation=30)

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# --- (Tùy chọn) Vẽ biểu đồ loss trong quá trình huấn luyện ---
if 'history' in locals() and history is not None:
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True)
    plt.show()

# --- 8. (Tùy chọn) Dự đoán cho các ngày tiếp theo ---
last_sequence_from_original_scaled = scaled_prices[-time_step:]
current_sequence = last_sequence_from_original_scaled.reshape(1, time_step, 1)

future_predictions_scaled = []
num_future_days = 30

for _ in range(num_future_days):
    next_pred_scaled = model.predict(current_sequence, verbose=0)
    future_predictions_scaled.append(next_pred_scaled[0, 0])
    current_sequence = np.append(current_sequence[:, 1:, :], next_pred_scaled.reshape(1, 1, 1), axis=1)

future_predictions = scaler.inverse_transform(np.array(future_predictions_scaled).reshape(-1, 1))

last_date_in_data = data.index[-1]
future_dates = pd.date_range(start=last_date_in_data + pd.Timedelta(days=1), periods=num_future_days)

plt.figure(figsize=(16, 8))
historical_dates_to_plot = data.index[-200:]
historical_prices_to_plot = data['Close'].iloc[-200:]

plt.plot(historical_dates_to_plot, historical_prices_to_plot, label='Actual Price (Recent History)')
plt.plot(future_dates, future_predictions, color='orange', label=f'Forecast for next {num_future_days} days', linestyle='--')

plt.title(f'AXISBANK LSTM Forecast for Next {num_future_days} Days')
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.legend()
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%d-%m-%Y'))
plt.gca().xaxis.set_major_locator(mdates.AutoDateLocator(minticks=10, maxticks=20))
plt.xticks(rotation=30)
plt.grid(True)
plt.tight_layout()
plt.show()

print(f"\nForecasted values for the next {num_future_days} days:")
for date_val, pred_price in zip(future_dates, future_predictions):
    print(f"{date_val.strftime('%Y-%m-%d')}: {pred_price[0]:.2f}")