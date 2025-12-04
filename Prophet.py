import pandas as pd
import numpy as np
from prophet import Prophet
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Đọc dữ liệu
file_path = "C:/Users/Dell/Downloads/AXISBANK.csv"
df = pd.read_csv(file_path)

# 2. Chọn và chuẩn bị dữ liệu
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')  # Sắp xếp theo thời gian tăng dần
df_prophet = df[['Date', 'Close']].copy()
df_prophet.rename(columns={'Date': 'ds', 'Close': 'y'}, inplace=True)

# 3. Chia dữ liệu: 90% train, 10% test
split_index = int(len(df_prophet) * 0.85)
train = df_prophet.iloc[:split_index]
test = df_prophet.iloc[split_index:]

# 4. Huấn luyện Prophet
model = Prophet(daily_seasonality=True)
model.fit(train)

# 5. Dự báo trên toàn bộ test set
future = model.make_future_dataframe(periods=len(test), freq='D')
forecast = model.predict(future)

# 6. Trích kết quả dự báo cho phần test
forecast_test = forecast[['ds', 'yhat']].set_index('ds').join(test.set_index('ds')).dropna()

# 7. Tính các chỉ số đánh giá
y_true = forecast_test['y']
y_pred = forecast_test['yhat']

# MAE
mae = mean_absolute_error(y_true, y_pred)

# RMSE
rmse = np.sqrt(mean_squared_error(y_true, y_pred))

# MAPE
mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

# Cumulative Net Return (giả sử không có cổ tức D)
P_initial = y_true.iloc[0]
P_final = y_true.iloc[-1]
r_net = ((P_final - P_initial) / P_initial) * 100

# Tỷ lệ Sharpe (giả sử Rf = 0)
daily_returns = y_true.pct_change().dropna()
excess_return = daily_returns  # Rf = 0
sharpe_ratio = excess_return.mean() / excess_return.std()

# Maximum Drawdown
cumulative = (1 + daily_returns).cumprod()
peak = cumulative.cummax()
drawdown = (peak - cumulative) / peak
max_drawdown = drawdown.max() * 100

# Sortino Ratio
downside_returns = daily_returns[daily_returns < 0]
sortino_ratio = excess_return.mean() / downside_returns.std()

# Jensen’s Alpha (giả sử benchmark return = mean của y_true)
benchmark_return = daily_returns.mean()
jensen_alpha = excess_return.mean() - benchmark_return

# 8. In kết quả
print("== Các chỉ số đánh giá dự báo Prophet ==")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAPE: {mape:.2f}%")
print(f"Cumulative Net Return: {r_net:.2f}%")
print(f"Sharpe Ratio: {sharpe_ratio:.4f}")
print(f"Maximum Drawdown (MDD): {max_drawdown:.2f}%")
print(f"Sortino Ratio: {sortino_ratio:.4f}")
print(f"Jensen’s Alpha: {jensen_alpha:.4f}")

# 9. Vẽ biểu đồ dự báo
model.plot(forecast)
plt.title("Dự báo giá đóng cửa cổ phiếu Axis Bank bằng Prophet")
plt.xlabel("Ngày")
plt.ylabel("Giá đóng cửa")
plt.show()
