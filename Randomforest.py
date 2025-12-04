# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import math
import sys
import io
import warnings
import traceback

# --- Cấu hình Encoding và Warnings ---
try:
    if hasattr(sys.stdout, 'buffer'):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    if hasattr(sys.stderr, 'buffer'):
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except Exception: pass
warnings.filterwarnings("ignore")

# --- Các tham số có thể điều chỉnh ---
FILE_PATH = r"C:\Users\Dell\Downloads\AXISBANK.csv"
TRAIN_TEST_SPLIT_RATIO = 0.8
TRADING_DAYS_PER_YEAR = 252
SAVE_RESULTS_TO_CSV = True
OUTPUT_CSV_FILENAME_RF = "rf_predictive_focus_results_v2.csv" # Đổi tên file output
RF_N_ESTIMATORS = 20 # Giảm để test nhanh hơn
RF_WINDOW_SIZE = 5    
RF_MAX_DEPTH = 10       
RF_MIN_SAMPLES_SPLIT = 10 
RF_MIN_SAMPLES_LEAF = 5  

# --- Hàm trợ giúp: Tính toán chỉ số hiệu suất và lỗi dự báo ---
def calculate_performance_metrics(label, cumulative_returns, actual_prices_for_error=None, predicted_prices=None):
    # print(f"DEBUG: CALL calculate_performance_metrics for '{label}'")
    metrics = {
        'cumulative_return_net': np.nan, 'sharpe_ratio': np.nan, 'max_drawdown': np.nan,
        'mape': np.nan, 'rmse': np.nan, 'mae': np.nan
    }
    try:
        returns_array = np.array(cumulative_returns)
        if len(returns_array) < 2: return metrics

        finite_values = returns_array[np.isfinite(returns_array)]
        finite_max = np.max(finite_values) if len(finite_values) > 0 else 1.0
        finite_min_positive = np.min(finite_values[finite_values > 1e-9]) if np.any(finite_values > 1e-9) else 1e-9
        returns_array = np.nan_to_num(returns_array, nan=1.0, posinf=finite_max, neginf=max(1e-9, finite_min_positive))
        returns_array[returns_array <= 1e-9] = 1e-9

        metrics['cumulative_return_net'] = returns_array[-1] - 1.0
        daily_gross_returns = returns_array[1:] / returns_array[:-1]
        daily_gross_returns = np.nan_to_num(daily_gross_returns, nan=1.0, posinf=1.0, neginf=1.0)
        daily_gross_returns[daily_gross_returns <= 0] = 1.0
        daily_net_returns = daily_gross_returns - 1.0

        std_dev = np.std(daily_net_returns)
        if std_dev > 1e-9 and len(daily_net_returns) > 1:
            metrics['sharpe_ratio'] = np.mean(daily_net_returns) / std_dev * np.sqrt(TRADING_DAYS_PER_YEAR)
        else: metrics['sharpe_ratio'] = 0.0

        peak = np.maximum.accumulate(returns_array)
        drawdown = (peak - returns_array) / peak
        drawdown = np.nan_to_num(drawdown, nan=0.0)
        metrics['max_drawdown'] = np.max(drawdown) if len(drawdown) > 0 else 0.0

        if actual_prices_for_error is not None and predicted_prices is not None:
            actuals = np.array(actual_prices_for_error); predictions_arr = np.array(predicted_prices)
            if len(actuals) == len(predictions_arr) and len(actuals) > 0:
                finite_mask = np.isfinite(actuals) & np.isfinite(predictions_arr)
                actuals_finite = actuals[finite_mask]; predictions_finite = predictions_arr[finite_mask]
                if len(actuals_finite) > 0:
                    metrics['rmse'] = np.sqrt(mean_squared_error(actuals_finite, predictions_finite))
                    metrics['mae'] = mean_absolute_error(actuals_finite, predictions_finite)
                    non_zero_mask = (np.abs(actuals_finite) > 1e-6)
                    actuals_mape = actuals_finite[non_zero_mask]; preds_mape = predictions_finite[non_zero_mask]
                    if len(actuals_mape) > 0:
                        ape = np.abs((actuals_mape - preds_mape) / actuals_mape) * 100
                        finite_ape = ape[np.isfinite(ape)]
                        if len(finite_ape) > 0: metrics['mape'] = np.mean(finite_ape)
        # print(f"DEBUG: Finished calculate_performance_metrics for '{label}'. Result: {metrics}")
        return metrics
    except Exception as e_calc: print(f"CRITICAL ERROR in calculate_performance_metrics for '{label}': {e_calc}"); traceback.print_exc(); return metrics

# --- Hàm trợ giúp: Chuẩn bị features cho Random Forest ---
def create_lagged_features(series_data, window_size):
    df = pd.DataFrame({'Close': series_data}) # series_data là một list/array các giá trị
    feature_names = []
    for i in range(1, window_size + 1):
        df[f'lag_{i}'] = df['Close'].shift(i)
        feature_names.append(f'lag_{i}')
    df['Target'] = df['Close'].shift(-1)
    df.dropna(inplace=True)
    
    X = df[feature_names] # Chỉ lấy các cột lag
    y = df['Target']
    return X, y

# --- Hàm trợ giúp: Chạy dự báo cuốn chiếu cho Random Forest ---
def run_rf_rolling_forecast(train_series_initial, test_series, window_size, n_estimators, max_depth, min_samples_split, min_samples_leaf):
    history_prices_list = list(train_series_initial.values) # Bắt đầu với dữ liệu train
    test_actual_prices = test_series.values # Array các giá thực tế của tập test
    
    rf_predictions = []
    rf_portfolio_cumulative_returns = [1.0] # Bắt đầu với vốn hóa 1.0
    
    model_rf = RandomForestRegressor(n_estimators=n_estimators, random_state=42, n_jobs=-1, 
                                     max_depth=max_depth, min_samples_split=min_samples_split, 
                                     min_samples_leaf=min_samples_leaf)

    print(f"DEBUG: Starting Random Forest (W:{window_size}, E:{n_estimators}, MD:{max_depth}) rolling forecast for {len(test_actual_prices) -1} steps...")
    num_steps = len(test_actual_prices) - 1 # Số lần dự báo = số điểm test - 1

    feature_names_ordered = [f'lag_{i}' for i in range(1, window_size + 1)]


    for i in range(num_steps):
        current_actual_price = test_actual_prices[i]
        next_actual_price = test_actual_prices[i+1]
        
        predicted_price_rf = current_actual_price # Fallback
        daily_portfolio_return_rf = 1.0      # Fallback

        # Chỉ huấn luyện và dự báo nếu có đủ dữ liệu lịch sử để tạo features
        if len(history_prices_list) >= window_size + 1: 
            try:
                # Chuẩn bị dữ liệu huấn luyện từ toàn bộ history_prices_list
                X_train_rf, y_train_rf = create_lagged_features(history_prices_list, window_size)

                if not X_train_rf.empty and not y_train_rf.empty:
                    model_rf.fit(X_train_rf, y_train_rf)
                    
                    # Input cho dự báo là window_size giá trị cuối cùng của history_prices_list
                    current_lags_for_prediction = history_prices_list[-window_size:]
                    # Tạo DataFrame một dòng cho dự báo, đảm bảo tên cột và thứ tự giống X_train_rf
                    X_predict_rf_dict = {f'lag_{j}': current_lags_for_prediction[window_size-j] for j in range(1, window_size + 1)}
                    X_predict_rf = pd.DataFrame([X_predict_rf_dict])[feature_names_ordered]


                    predicted_price_rf = model_rf.predict(X_predict_rf)[0]
                    if not np.isfinite(predicted_price_rf):
                        predicted_price_rf = current_actual_price 
            except ValueError as ve_rf: # Bắt lỗi cụ thể hơn nếu X_predict_rf có vấn đề
                # print(f"  DEBUG RF ValueError at step {i}: {ve_rf}. Using fallback.")
                pass # Sử dụng fallback
            except Exception as e_rf:
                # print(f"  DEBUG RF Other Error at step {i}: {e_rf}. Using fallback.")
                pass
        
        # Chiến lược giao dịch
        if predicted_price_rf > current_actual_price and current_actual_price > 1e-6:
            if np.isfinite(next_actual_price) and next_actual_price > 1e-9:
                daily_portfolio_return_rf = next_actual_price / current_actual_price
        
        if not np.isfinite(daily_portfolio_return_rf) or daily_portfolio_return_rf <= 0:
            daily_portfolio_return_rf = 1.0

        rf_predictions.append(predicted_price_rf)
        
        last_cumulative = rf_portfolio_cumulative_returns[-1]
        next_cumulative = last_cumulative
        if np.isfinite(last_cumulative) and last_cumulative > 0 and np.isfinite(daily_portfolio_return_rf):
             next_cumulative_calc = last_cumulative * daily_portfolio_return_rf
             if np.isfinite(next_cumulative_calc):
                  next_cumulative = next_cumulative_calc
        rf_portfolio_cumulative_returns.append(next_cumulative)
        
        # Thêm giá thực tế của ngày HIỆN TẠI (current_actual_price) vào lịch sử cho lần huấn luyện tiếp theo
        history_prices_list.append(current_actual_price)

        if (i + 1) % 100 == 0 or (i + 1) == num_steps:
             print(f"  RF Rolling Forecast: Step {i+1}/{num_steps}...")
             
    print(f"DEBUG: Finished RF rolling forecast.")
    return rf_portfolio_cumulative_returns, rf_predictions

# --- Hàm chính ---
def main_rf():
    print("--- Bắt đầu Chương trình Backtest Random Forest (Tập trung vào Dự báo) ---")

    # Bước 1: Tải và chuẩn bị dữ liệu
    print(f"\n[Bước 1] Đang tải và chuẩn bị dữ liệu từ: {FILE_PATH}...")
    try:
        try: data = pd.read_csv(FILE_PATH, encoding='utf-8', parse_dates=['Date'], index_col='Date')
        except UnicodeDecodeError: data = pd.read_csv(FILE_PATH, encoding='ISO-8859-1', parse_dates=['Date'], index_col='Date')
        if 'Close' not in data.columns: raise ValueError("Lỗi: Không tìm thấy cột 'Close'.")
        price_data = data[['Close']].dropna()
        if price_data.empty: raise ValueError("Lỗi: Không còn dữ liệu 'Close' sau khi dropna.")
        if not pd.api.types.is_numeric_dtype(price_data['Close']):
            price_data['Close'] = pd.to_numeric(price_data['Close'], errors='coerce')
            price_data.dropna(inplace=True)
            if price_data.empty: raise ValueError("Lỗi: Không còn dữ liệu sau khi chuyển 'Close' sang số.")
        price_data['Daily Return'] = price_data['Close'].pct_change().fillna(0) # Cho Benchmark
        print(f"  Dữ liệu đã chuẩn bị xong. Tổng số điểm: {len(price_data)}")
    except Exception as e: print(f"Lỗi tải/chuẩn bị dữ liệu: {e}"); traceback.print_exc(); sys.exit(1)

    # Bước 2: Chia dữ liệu
    print("\n[Bước 2] Đang chia dữ liệu Train/Test...")
    train_size = int(len(price_data) * TRAIN_TEST_SPLIT_RATIO)
    train_data = price_data[:train_size]; test_data = price_data[train_size:]
    if len(test_data) < RF_WINDOW_SIZE + 2: 
        print(f"Lỗi: Tập test ({len(test_data)}) quá nhỏ cho RF window ({RF_WINDOW_SIZE}). Cần ít nhất {RF_WINDOW_SIZE + 2} điểm."); sys.exit(1)
    print(f"  Chia dữ liệu: {len(train_data)} train, {len(test_data)} test.")

    # Bước 3: Backtest Random Forest
    print(f"\n[Bước 3] Đang backtest chiến lược Random Forest...")
    try:
        rf_portfolio_returns, rf_predictions = run_rf_rolling_forecast(
            train_data['Close'], test_data['Close'], 
            RF_WINDOW_SIZE, RF_N_ESTIMATORS,
            RF_MAX_DEPTH, RF_MIN_SAMPLES_SPLIT, RF_MIN_SAMPLES_LEAF
        )
    except Exception as e: print(f"Lỗi backtest RF: {e}"); traceback.print_exc(); sys.exit(1)

    # Bước 4: Tính Benchmark
    print("\n[Bước 4] Đang tính toán hiệu suất Benchmark (Buy and Hold)...")
    benchmark_cumulative_returns = [1.0]
    test_prices_arr = test_data['Close'].values # Sử dụng .values để có numpy array
    try:
        for i in range(len(test_prices_arr) - 1):
            current_price = test_prices_arr[i]; next_price = test_prices_arr[i+1]
            daily_benchmark_return = 1.0
            if current_price > 1e-6:
                 daily_return_calc = next_price / current_price
                 if np.isfinite(daily_return_calc) and daily_return_calc > 0:
                      daily_benchmark_return = daily_return_calc
            last_cumulative = benchmark_cumulative_returns[-1]
            next_cumulative = last_cumulative 
            if np.isfinite(last_cumulative) and last_cumulative > 0 and np.isfinite(daily_benchmark_return):
                 next_cumulative_calc = last_cumulative * daily_benchmark_return
                 if np.isfinite(next_cumulative_calc): next_cumulative = next_cumulative_calc
            benchmark_cumulative_returns.append(next_cumulative)
        print(f"  Hoàn thành Benchmark.")
    except Exception as e: print(f"Lỗi tính Benchmark: {e}"); traceback.print_exc(); benchmark_cumulative_returns = [1.0] * len(test_data)

    # Bước 5: Tính chỉ số đánh giá
    print("\n[Bước 5] Đang tính toán chỉ số đánh giá...")
    benchmark_metrics = calculate_performance_metrics("Benchmark (Chiến lược)", benchmark_cumulative_returns)
    
    # actual_prices_for_error là giá thực tế trong tập test, bắt đầu từ ngày thứ hai
    # rf_predictions có độ dài len(test_data)-1, tương ứng với actual_prices_for_error
    actual_prices_for_error = test_data['Close'].values[1:] 
    
    min_len_err = min(len(actual_prices_for_error), len(rf_predictions))
    actual_rf_final = actual_prices_for_error[:min_len_err]
    rf_predictions_final = rf_predictions[:min_len_err]
    
    rf_metrics = calculate_performance_metrics(
        f"Random Forest (W:{RF_WINDOW_SIZE},E:{RF_N_ESTIMATORS})", 
        rf_portfolio_returns,
        actual_prices_for_error=actual_rf_final, 
        predicted_prices=rf_predictions_final
    )

    # Bước 6: In kết quả
    try:
        print("\n" + "="*70); print(" ⭐ KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH RANDOM FOREST ⭐"); print("="*70)
        print(f"\n--- Mô hình Random Forest (W:{RF_WINDOW_SIZE}, E:{RF_N_ESTIMATORS}, MD:{RF_MAX_DEPTH}) ---")
        print(f"  Đánh giá Độ chính xác Dự báo Giá:")
        mape, rmse, mae = rf_metrics.get('mape',np.nan), rf_metrics.get('rmse',np.nan), rf_metrics.get('mae',np.nan)
        print(f"    + MAPE:               {mape:>11.2f}%" if np.isfinite(mape) else f"{'NaN':>12}")
        print(f"    + RMSE:               {rmse:>12.2f}" if np.isfinite(rmse) else f"{'NaN':>12}")
        print(f"    + MAE:                {mae:>12.2f}" if np.isfinite(mae) else f"{'NaN':>12}")

        print(f"\n  Hiệu suất Chiến lược Giao dịch (dựa trên dự báo RF):")
        print(f"    + Lợi nhuận tích lũy ròng:    {rf_metrics.get('cumulative_return_net', np.nan):>12.2%}")
        print(f"    + Tỷ lệ Sharpe (năm):       {rf_metrics.get('sharpe_ratio', np.nan):>12.2f}")
        print(f"    + Mức sụt giảm tối đa:     {rf_metrics.get('max_drawdown', np.nan):>12.2%}")
        
        print("\n--- Tham khảo: Benchmark (Buy and Hold) ---") # Giữ lại để so sánh hiệu suất chiến lược
        print(f"  + Lợi nhuận tích lũy ròng:    {benchmark_metrics.get('cumulative_return_net', np.nan):>12.2%}")
        print(f"  + Tỷ lệ Sharpe (năm):       {benchmark_metrics.get('sharpe_ratio', np.nan):>12.2f}")
        print(f"  + Mức sụt giảm tối đa:     {benchmark_metrics.get('max_drawdown', np.nan):>12.2%}")
        print("-"*70)
    except Exception as e_print: print(f"Lỗi khi in kết quả: {e_print}"); traceback.print_exc()

    # --- Bước 7: Vẽ biểu đồ ---
    print("\n[Bước 7] Đang vẽ biểu đồ...")
    try:
        fig, axs = plt.subplots(2, 1, figsize=(15, 12), sharex=True, gridspec_kw={'height_ratios': [1, 1]})
        
        # Biểu đồ 1: So sánh Giá thực tế và Giá dự báo RF
        # Index cho trục x của biểu đồ này sẽ là index của test_data từ điểm thứ hai trở đi,
        # giới hạn bởi độ dài của actual_rf_final (hoặc rf_predictions_final).
        plot_index_pred_actual = test_data.index[1 : len(actual_rf_final) + 1]

        if len(plot_index_pred_actual) == len(actual_rf_final) and len(plot_index_pred_actual) > 0 :
            axs[0].plot(plot_index_pred_actual, actual_rf_final, label='Giá Thực tế (Test)', color='blue', lw=1.5, alpha=0.8)
            axs[0].plot(plot_index_pred_actual, rf_predictions_final, label=f'Giá Dự báo Random Forest', color='purple', lw=1.5, linestyle='--')
            axs[0].set_title(f'So sánh Giá Thực tế và Dự báo Random Forest')
            axs[0].set_ylabel('Giá Cổ phiếu')
            axs[0].legend(); axs[0].grid(True, linestyle='--', alpha=0.7)
        else: print("  Cảnh báo: Không đủ dữ liệu hoặc độ dài không khớp để vẽ biểu đồ so sánh giá RF.")

        # Biểu đồ 2: So sánh Hiệu suất Chiến lược RF và Benchmark
        min_plot_len_returns = min(len(test_data), len(benchmark_cumulative_returns), len(rf_portfolio_returns))
        if min_plot_len_returns < 2: print("  Cảnh báo: Không đủ dữ liệu để vẽ biểu đồ lợi nhuận RF.")
        else:
            plot_index_returns = test_data.index[:min_plot_len_returns]
            axs[1].plot(plot_index_returns, benchmark_cumulative_returns[:min_plot_len_returns], label='Benchmark (Buy and Hold)', color='green', lw=1.5)
            axs[1].plot(plot_index_returns, rf_portfolio_returns[:min_plot_len_returns], label=f'Chiến lược Random Forest', color='blue', lw=1.5)
            axs[1].set_title('Hiệu suất Chiến lược Random Forest vs Benchmark')
            axs[1].set_xlabel('Ngày'); axs[1].set_ylabel('Lợi nhuận gộp tích lũy')
            axs[1].legend(); axs[1].grid(True, linestyle='--', alpha=0.7)
        
        plt.xticks(rotation=45); plt.tight_layout(); plt.show()
        print("  Hoàn thành vẽ biểu đồ.")
    except Exception as e_plot: print(f"Lỗi vẽ biểu đồ: {e_plot}"); traceback.print_exc()

    # --- Bước 8: Xuất CSV ---
    if SAVE_RESULTS_TO_CSV:
        print(f"\n[Bước 8] Đang lưu kết quả Random Forest ra file '{OUTPUT_CSV_FILENAME_RF}'...")
        try:
            num_test_points = len(test_data)
            # Căn chỉnh padded_rf_preds với index của test_data
            # rf_predictions có len(test_data)-1 phần tử, tương ứng với test_data.index[1:]
            padded_rf_preds = [np.nan] + rf_predictions 
            # Đảm bảo độ dài tối đa là num_test_points
            if len(padded_rf_preds) > num_test_points:
                padded_rf_preds = padded_rf_preds[:num_test_points]
            elif len(padded_rf_preds) < num_test_points:
                 padded_rf_preds.extend([np.nan] * (num_test_points - len(padded_rf_preds)))
            
            dates_out = test_data.index
            actual_prices_out = test_data['Close'].values
            
            # Đảm bảo các chuỗi lợi nhuận có cùng độ dài với test_data
            benchmark_out = (benchmark_cumulative_returns + [np.nan] * num_test_points)[:num_test_points]
            rf_ret_out    = (rf_portfolio_cumulative_returns + [np.nan] * num_test_points)[:num_test_points]

            results_df = pd.DataFrame({
                'Actual_Close': actual_prices_out,
                'Benchmark_Cumulative_Return': benchmark_out,
                f'RF_W{RF_WINDOW_SIZE}_E{RF_N_ESTIMATORS}_Cumulative_Return': rf_ret_out,
                f'RF_W{RF_WINDOW_SIZE}_E{RF_N_ESTIMATORS}_Prediction': padded_rf_preds,
            }, index=dates_out)
            results_df.index.name = 'Date'
            results_df.to_csv(OUTPUT_CSV_FILENAME_RF)
            print(f"  Đã lưu kết quả vào '{OUTPUT_CSV_FILENAME_RF}'.")
        except Exception as e_csv: print(f"Lỗi xuất CSV: {e_csv}"); traceback.print_exc()
        
    print("\n--- Chương trình Random Forest hoàn tất ---")

if __name__ == "__main__":
    try:
        main_rf()
    except Exception as e_global:
        print(f"\nCRITICAL GLOBAL ERROR in main_rf(): {e_global}"); traceback.print_exc()
