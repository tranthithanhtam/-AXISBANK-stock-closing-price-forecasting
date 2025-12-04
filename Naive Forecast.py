import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split # Vẫn dùng để chia tập test
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

# --- Helper Functions for Metrics (Giữ nguyên từ code trước) ---
def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    if not np.any(mask):
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def calculate_max_drawdown(price_series):
    if not isinstance(price_series, pd.Series):
        price_series = pd.Series(price_series)
    if price_series.empty:
        return np.nan
    cumulative_max = price_series.cummax()
    drawdown = (cumulative_max - price_series) / cumulative_max
    max_drawdown_value = drawdown.max()
    return max_drawdown_value * 100

def calculate_cumulative_net_return(price_series, dividends_sum=0):
    if len(price_series) < 2:
        return 0
    p_initial = price_series.iloc[0]
    p_final = price_series.iloc[-1]
    if p_initial == 0: return np.nan
    return ((p_final - p_initial + dividends_sum) / p_initial) * 100

def calculate_sharpe_ratio(returns_series, risk_free_rate_daily):
    if returns_series.empty:
        return np.nan
    excess_returns = returns_series - risk_free_rate_daily
    mean_excess_return = excess_returns.mean()
    std_excess_return = excess_returns.std()
    if std_excess_return == 0 or pd.isna(std_excess_return):
        return np.nan if pd.isna(mean_excess_return) or mean_excess_return == 0 else (np.inf if mean_excess_return > 0 else -np.inf)
    daily_sharpe = mean_excess_return / std_excess_return
    annualized_sharpe = daily_sharpe * np.sqrt(252) # Assuming 252 trading days
    return annualized_sharpe

def calculate_sortino_ratio(returns_series, risk_free_rate_daily, target_return_daily=0):
    if returns_series.empty:
        return np.nan
    excess_returns = returns_series - risk_free_rate_daily
    mean_excess_return = excess_returns.mean()
    downside_returns = excess_returns[excess_returns < (target_return_daily - risk_free_rate_daily)]
    if len(downside_returns) == 0:
        return np.inf if mean_excess_return > 0 else (0 if mean_excess_return == 0 else -np.inf)
    downside_std = downside_returns.std()
    if downside_std == 0 or pd.isna(downside_std):
         return np.nan if pd.isna(mean_excess_return) or mean_excess_return == 0 else (np.inf if mean_excess_return > 0 else -np.inf)
    daily_sortino = mean_excess_return / downside_std
    annualized_sortino = daily_sortino * np.sqrt(252)
    return annualized_sortino

# --- Load and Prepare Data ---
file_path = r"C:\Users\Dell\Downloads\AXISBANK.csv"
try:
    df = pd.read_csv(file_path)
except FileNotFoundError:
    print(f"Error: File {file_path} not found. Please ensure the file path is correct.")
    exit()
except Exception as e:
    print(f"Error reading CSV file: {e}")
    exit()

df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y', errors='coerce')
df.dropna(subset=['Date'], inplace=True)
df.set_index('Date', inplace=True)
df.sort_index(inplace=True)

df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
df.dropna(subset=['Close'], inplace=True) # Đảm bảo 'Close' không có NaN trước khi shift

# Mục tiêu là giá đóng cửa của ngày hôm sau
df['Next_Close'] = df['Close'].shift(-1)

# Dữ liệu cho đánh giá: chúng ta cần 'Close' (để làm dự đoán ngây thơ) và 'Next_Close' (giá trị thực)
# Loại bỏ hàng cuối cùng vì 'Next_Close' sẽ là NaN
eval_data = df[['Close', 'Next_Close']].copy()
eval_data.dropna(inplace=True) # Loại bỏ hàng có NaN (chủ yếu là hàng cuối cùng)

if eval_data.empty or len(eval_data) < 2:
    print("Error: Not enough data after dropping NaN for evaluation.")
    exit()

# --- Chia dữ liệu thành tập "huấn luyện" và tập kiểm tra (mặc dù Naive không cần huấn luyện) ---
# Chúng ta vẫn chia để có thể so sánh trên cùng một tập kiểm tra với các mô hình khác
# X_eval sẽ là giá Close của ngày T, y_eval_true sẽ là giá Close của ngày T+1
X_eval = eval_data['Close']
y_eval_true = eval_data['Next_Close']

_, X_test_naive, _, y_test_naive = train_test_split(X_eval, y_eval_true, test_size=0.2, shuffle=False)
# X_test_naive bây giờ chứa giá trị Close của ngày T (dùng làm dự đoán cho T+1)
# y_test_naive chứa giá trị Close thực tế của ngày T+1

if X_test_naive.empty or y_test_naive.empty:
    print("Error: Test set is empty after split. Check data size.")
    exit()

# --- Tạo dự đoán Naive trên tập kiểm tra ---
# Dự đoán cho Next_Close tại thời điểm i là giá Close tại thời điểm i
y_pred_naive_test = X_test_naive.copy() # Giá trị của ngày T được dùng để dự đoán cho ngày T+1

# --- Đánh giá mô hình Naive trên tập kiểm tra ---
mae_naive = mean_absolute_error(y_test_naive, y_pred_naive_test)
mse_naive = mean_squared_error(y_test_naive, y_pred_naive_test)
rmse_naive = np.sqrt(mse_naive)
mape_naive = mean_absolute_percentage_error(y_test_naive, y_pred_naive_test)

# Tính các chỉ số tài chính dựa trên giá THỰC TẾ của tập kiểm tra
# (giống như đã làm với các mô hình khác để so sánh cơ sở)
actual_returns_test_naive = y_test_naive.pct_change().dropna()
ANNUAL_RISK_FREE_RATE = 0.04
DAILY_RISK_FREE_RATE = (1 + ANNUAL_RISK_FREE_RATE)**(1/252) - 1

cumulative_return_actual_test_naive = calculate_cumulative_net_return(y_test_naive, dividends_sum=0)
sharpe_ratio_actual_test_naive = calculate_sharpe_ratio(actual_returns_test_naive, DAILY_RISK_FREE_RATE)
sortino_ratio_actual_test_naive = calculate_sortino_ratio(actual_returns_test_naive, DAILY_RISK_FREE_RATE)
mdd_actual_test_naive = calculate_max_drawdown(y_test_naive)

print("\n--- Naive Forecast (Last Value) Evaluation on Test Set ---")
print(f"Mean Absolute Error (MAE) of price prediction: {mae_naive:.2f}")
print(f"Root Mean Squared Error (RMSE) of price prediction: {rmse_naive:.2f}")
print(f"Mean Absolute Percentage Error (MAPE) of price prediction: {mape_naive:.2f}%")
print("--- Metrics based on ACTUAL stock performance in the test period (for baseline comparison) ---")
print(f"Cumulative Net Return (Actual, no dividends): {cumulative_return_actual_test_naive:.2f}%")
print(f"Annualized Sharpe Ratio (Actual, Rf={ANNUAL_RISK_FREE_RATE*100:.1f}%): {sharpe_ratio_actual_test_naive:.2f}")
print(f"Annualized Sortino Ratio (Actual, Rf={ANNUAL_RISK_FREE_RATE*100:.1f}%): {sortino_ratio_actual_test_naive:.2f}")
print(f"Maximum Drawdown (Actual): {mdd_actual_test_naive:.2f}%")
print("--------------------------------------------------------------------")

# --- Vẽ đồ thị ---
plt.figure(figsize=(14, 7))
plt.plot(y_test_naive.index, y_test_naive, label='Actual Next Day Close', color='blue', alpha=0.7)
plt.plot(y_test_naive.index, y_pred_naive_test, label='Naive Predicted Next Day Close', color='green', linestyle='--', alpha=0.7)
plt.title('Stock Price Prediction: Actual vs. Naive Forecast (Test Set)')
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# --- Dự đoán cho ngày tiếp theo bằng Naive Forecast ---
# Giá trị cuối cùng quan sát được trong toàn bộ dữ liệu
last_observed_close = df['Close'].iloc[-1]

if pd.isna(last_observed_close):
    print("\nWarning: 'Close' value of the very last day in the CSV is NaN.")
    print("Cannot make a Naive prediction for the next day.")
    exit()

predicted_for_tomorrow_naive = last_observed_close # Dự đoán Naive

last_date_in_data = df.index[-1]
print(f"\n--- Naive Forecast Prediction for the Day After {last_date_in_data.strftime('%Y-%m-%d')} ---")
print(f"Last available Close Price (on {last_date_in_data.strftime('%Y-%m-%d')}): {last_observed_close:.2f}")
print(f">>> Naive Predicted Close Price for the next trading day: {predicted_for_tomorrow_naive:.2f}")