# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima
from sklearn.metrics import mean_squared_error, mean_absolute_error
import math
import sys
import io
import warnings
import traceback

# --- Cấu hình Encoding và Warnings ---
# (Giữ nguyên)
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
TRADING_DAYS_PER_YEAR = 252 # Vẫn giữ để tính Sharpe cho chiến lược
SAVE_RESULTS_TO_CSV = True
OUTPUT_CSV_FILENAME_ARIMA = "arima_predictive_focus_results.csv"
AUTO_ARIMA_MAX_P = 5
AUTO_ARIMA_MAX_Q = 5
AUTO_ARIMA_MAX_D = 2

# --- Hàm trợ giúp: Tính toán chỉ số hiệu suất và lỗi dự báo ---
# (Hàm calculate_performance_metrics giữ nguyên như phiên bản debug trước đó
#  vì nó đã bao gồm cả tính toán lỗi dự báo)
def calculate_performance_metrics(label, cumulative_returns, actual_prices_for_error=None, predicted_prices=None):
    # ... (Copy toàn bộ hàm calculate_performance_metrics từ câu trả lời trước) ...
    print(f"DEBUG: CALL calculate_performance_metrics for '{label}'")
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
            actuals = np.array(actual_prices_for_error)
            predictions_arr = np.array(predicted_prices)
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

# --- Hàm trợ giúp: Chạy dự báo cuốn chiếu ARIMA ---
# (Giữ nguyên hàm run_arima_rolling_forecast như trước)
def run_arima_rolling_forecast(train_series, test_series, order):
    history = list(train_series.values)
    test_actual_prices = test_series.values
    predictions = []
    portfolio_cumulative_returns = [1.0]
    print(f"DEBUG: Starting ARIMA({order}) rolling forecast for {len(test_actual_prices) -1} steps...")
    num_steps = len(test_actual_prices) - 1

    for i in range(num_steps):
        current_actual_price = test_actual_prices[i]
        next_actual_price = test_actual_prices[i+1]
        predicted_price = current_actual_price 
        daily_portfolio_return = 1.0 

        if current_actual_price > 1e-6:
            try:
                model = ARIMA(history, order=order)
                model_fit = model.fit()
                forecast_result = model_fit.forecast(steps=1)
                predicted_price = forecast_result[0]
                if not np.isfinite(predicted_price): predicted_price = current_actual_price 
                if predicted_price > current_actual_price:
                    if np.isfinite(next_actual_price) and next_actual_price > 1e-9 and np.isfinite(current_actual_price) and current_actual_price > 1e-9:
                         daily_portfolio_return = next_actual_price / current_actual_price
                if not np.isfinite(daily_portfolio_return) or daily_portfolio_return <= 0:
                     daily_portfolio_return = 1.0 
            except Exception as e: pass 
        
        predictions.append(predicted_price)
        last_cumulative_return = portfolio_cumulative_returns[-1]
        next_cumulative_return = last_cumulative_return 
        if np.isfinite(last_cumulative_return) and last_cumulative_return > 0 and np.isfinite(daily_portfolio_return):
             next_cumulative_calc = last_cumulative_return * daily_portfolio_return
             if np.isfinite(next_cumulative_calc): next_cumulative_return = next_cumulative_calc
        portfolio_cumulative_returns.append(next_cumulative_return)
        history.append(current_actual_price)
        
        if (i + 1) % 200 == 0 or (i + 1) == num_steps:
             print(f"  ARIMA Rolling Forecast: Step {i+1}/{num_steps}...")
    print(f"DEBUG: Finished ARIMA rolling forecast.")
    return portfolio_cumulative_returns, predictions

# --- Hàm chính ---
def main_arima():
    print("--- Bắt đầu Chương trình Backtest ARIMA (Tập trung vào Dự báo) ---")

    # --- Bước 1: Tải và chuẩn bị dữ liệu ---
    print(f"\n[Bước 1] Đang tải và chuẩn bị dữ liệu từ: {FILE_PATH}...")
    # ... (logic tải và chuẩn bị dữ liệu giữ nguyên) ...
    try:
        try: data = pd.read_csv(FILE_PATH, encoding='utf-8', parse_dates=['Date'], index_col='Date')
        except UnicodeDecodeError: data = pd.read_csv(FILE_PATH, encoding='ISO-8859-1', parse_dates=['Date'], index_col='Date')
        print("  Tải dữ liệu thành công.")
        if 'Close' not in data.columns: raise ValueError("Lỗi: Không tìm thấy cột 'Close'.")
        price_data = data[['Close']].dropna()
        if price_data.empty: raise ValueError("Lỗi: Không còn dữ liệu 'Close' sau khi dropna.")
        if not pd.api.types.is_numeric_dtype(price_data['Close']):
            price_data['Close'] = pd.to_numeric(price_data['Close'], errors='coerce')
            price_data.dropna(inplace=True)
            if price_data.empty: raise ValueError("Lỗi: Không còn dữ liệu sau khi chuyển 'Close' sang số.")
        price_data['Daily Return'] = price_data['Close'].pct_change().fillna(0) # Cần cho benchmark nếu vẫn muốn hiển thị
        print(f"  Dữ liệu đã chuẩn bị xong. Tổng số điểm: {len(price_data)}")
    except Exception as e: print(f"Lỗi tải/chuẩn bị dữ liệu: {e}"); traceback.print_exc(); sys.exit(1)

    # --- Bước 2: Chia dữ liệu ---
    print("\n[Bước 2] Đang chia dữ liệu Train/Test...")
    # ... (logic chia dữ liệu giữ nguyên) ...
    train_size = int(len(price_data) * TRAIN_TEST_SPLIT_RATIO)
    train_data = price_data[:train_size]; test_data = price_data[train_size:]
    if len(test_data) < 2: print("Lỗi: Tập test quá nhỏ."); sys.exit(1)
    print(f"  Chia dữ liệu: {len(train_data)} train, {len(test_data)} test.")


    # --- Bước 3: Tìm tham số ARIMA ---
    print(f"\n[Bước 3] Đang tìm tham số ARIMA tối ưu...")
    # ... (logic auto_arima giữ nguyên) ...
    best_order_arima = (1, 1, 1)
    try:
        auto_model = auto_arima(train_data['Close'], seasonal=False, stepwise=True,
                                suppress_warnings=True, error_action='ignore', trace=False,
                                max_p=AUTO_ARIMA_MAX_P, max_q=AUTO_ARIMA_MAX_Q, max_d=AUTO_ARIMA_MAX_D)
        best_order_arima = auto_model.order
        print(f"  Tham số ARIMA tối ưu: {best_order_arima}")
    except Exception as e: print(f"  Lỗi auto_arima: {e}. Sử dụng {best_order_arima} mặc định.")


    # --- Bước 4: Backtest ARIMA (Lấy cả dự báo và lợi nhuận chiến lược) ---
    print(f"\n[Bước 4] Đang backtest chiến lược ARIMA {best_order_arima}...")
    # ... (logic run_arima_rolling_forecast giữ nguyên) ...
    try:
         arima_portfolio_returns, arima_predictions = run_arima_rolling_forecast(
            train_data['Close'], test_data['Close'], best_order_arima
         )
    except Exception as e: print(f"Lỗi backtest ARIMA: {e}"); traceback.print_exc(); sys.exit(1)


    # --- Bước 5: Tính Benchmark (Buy and Hold) - Vẫn giữ để tham khảo ---
    print("\n[Bước 5] Đang tính toán hiệu suất Benchmark (Buy and Hold)...")
    # ... (logic tính benchmark giữ nguyên) ...
    benchmark_cumulative_returns = [1.0]
    test_prices = test_data['Close'].values
    try:
        for i in range(len(test_prices) - 1):
            current_price = test_prices[i]; next_price = test_prices[i+1]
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


    # --- Bước 6: Tính chỉ số đánh giá ---
    print("\n[Bước 6] Đang tính toán chỉ số đánh giá...")
    # Không cần tính chỉ số lỗi cho benchmark ở đây vì ta tập trung vào dự báo của mô hình
    benchmark_metrics = calculate_performance_metrics("Benchmark (Chiến lược)", benchmark_cumulative_returns) 
    
    # actual_prices_for_error là giá thực tế trong tập test, bắt đầu từ ngày thứ hai
    # vì dự báo đầu tiên (arima_predictions[0]) là cho actuals_series.iloc[1]
    actual_prices_for_error = test_data['Close'].values[1:] 
    
    min_len_err = min(len(actual_prices_for_error), len(arima_predictions))
    actual_arima_final = actual_prices_for_error[:min_len_err]
    arima_predictions_final = arima_predictions[:min_len_err]
    
    arima_metrics = calculate_performance_metrics(
        f"ARIMA{best_order_arima}", 
        arima_portfolio_returns, # Lợi nhuận của chiến lược dựa trên dự báo
        actual_prices_for_error=actual_arima_final, # Giá thực tế để so sánh dự báo
        predicted_prices=arima_predictions_final    # Giá dự báo
    )

    # --- Bước 7: In kết quả ---
    try:
        print("\n" + "="*70); print(" ⭐ KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH ARIMA ⭐"); print("="*70)
        
        print(f"\n--- Mô hình ARIMA {best_order_arima} ---")
        print(f"  Đánh giá Độ chính xác Dự báo Giá:")
        mape, rmse, mae = arima_metrics.get('mape',np.nan), arima_metrics.get('rmse',np.nan), arima_metrics.get('mae',np.nan)
        print(f"    + MAPE:               {mape:>11.2f}%" if np.isfinite(mape) else f"{'NaN':>12}")
        print(f"    + RMSE:               {rmse:>12.2f}" if np.isfinite(rmse) else f"{'NaN':>12}")
        print(f"    + MAE:                {mae:>12.2f}" if np.isfinite(mae) else f"{'NaN':>12}")
        
        print(f"\n  Hiệu suất Chiến lược Giao dịch (dựa trên dự báo ARIMA):")
        print(f"    + Lợi nhuận tích lũy ròng:    {arima_metrics.get('cumulative_return_net', np.nan):>12.2%}")
        print(f"    + Tỷ lệ Sharpe (năm):       {arima_metrics.get('sharpe_ratio', np.nan):>12.2f}")
        print(f"    + Mức sụt giảm tối đa:     {arima_metrics.get('max_drawdown', np.nan):>12.2%}")

        print("\n--- Tham khảo: Benchmark (Buy and Hold) ---")
        print(f"  + Lợi nhuận tích lũy ròng:    {benchmark_metrics.get('cumulative_return_net', np.nan):>12.2%}")
        print(f"  + Tỷ lệ Sharpe (năm):       {benchmark_metrics.get('sharpe_ratio', np.nan):>12.2f}")
        print(f"  + Mức sụt giảm tối đa:     {benchmark_metrics.get('max_drawdown', np.nan):>12.2%}")
        print("-"*70)
    except Exception as e_print: print(f"Lỗi khi in kết quả: {e_print}"); traceback.print_exc()


    # --- Bước 8: Vẽ biểu đồ ---
    print("\n[Bước 8] Đang vẽ biểu đồ...")
    try:
        fig, axs = plt.subplots(2, 1, figsize=(15, 12), sharex=True) # Tạo 2 subplot
        
        # Biểu đồ 1: So sánh Giá thực tế và Giá dự báo của ARIMA
        # Cần căn chỉnh index cho arima_predictions_final và actual_arima_final
        # actual_arima_final là test_data['Close'].values[1:min_len_err+1]
        # arima_predictions_final là dự báo cho những ngày đó.
        # Index của test_data bắt đầu từ train_size.
        # Index cho phần dự báo/thực tế này sẽ là test_data.index[1 : min_len_err+1]
        
        plot_index_pred_actual = test_data.index[1:min_len_err+1]

        if len(plot_index_pred_actual) == len(actual_arima_final) and len(plot_index_pred_actual) == len(arima_predictions_final) and len(plot_index_pred_actual) > 0 :
            axs[0].plot(plot_index_pred_actual, actual_arima_final, label='Giá Thực tế (Test)', color='blue', lw=1.5, alpha=0.8)
            axs[0].plot(plot_index_pred_actual, arima_predictions_final, label=f'Giá Dự báo ARIMA {best_order_arima}', color='orange', lw=1.5, linestyle='--')
            axs[0].set_title(f'So sánh Giá Thực tế và Dự báo ARIMA {best_order_arima}')
            axs[0].set_ylabel('Giá Cổ phiếu')
            axs[0].legend()
            axs[0].grid(True, linestyle='--', alpha=0.7)
        else:
            print("  Cảnh báo: Không đủ dữ liệu hoặc độ dài không khớp để vẽ biểu đồ so sánh giá.")


        # Biểu đồ 2: So sánh Hiệu suất Chiến lược
        min_plot_len_returns = min(len(test_data), len(benchmark_cumulative_returns), len(arima_portfolio_returns))
        if min_plot_len_returns < 2: print("  Cảnh báo: Không đủ dữ liệu để vẽ biểu đồ lợi nhuận.")
        else:
            plot_index_returns = test_data.index[:min_plot_len_returns]
            axs[1].plot(plot_index_returns, benchmark_cumulative_returns[:min_plot_len_returns], label='Benchmark (Buy and Hold)', color='green', lw=1.5)
            axs[1].plot(plot_index_returns, arima_portfolio_returns[:min_plot_len_returns], label=f'Chiến lược ARIMA {best_order_arima}', color='red', lw=1.5)
            axs[1].set_title('Hiệu suất Chiến lược ARIMA vs Benchmark')
            axs[1].set_xlabel('Ngày')
            axs[1].set_ylabel('Lợi nhuận gộp tích lũy')
            axs[1].legend()
            axs[1].grid(True, linestyle='--', alpha=0.7)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
        print("  Hoàn thành vẽ biểu đồ.")
    except Exception as e_plot: print(f"Lỗi vẽ biểu đồ: {e_plot}"); traceback.print_exc()

    # --- Bước 9: Xuất CSV ---
    # (Logic xuất CSV giữ nguyên, nó đã bao gồm cả dự báo)
    if SAVE_RESULTS_TO_CSV:
        print(f"\n[Bước 9] Đang lưu kết quả ARIMA ra file '{OUTPUT_CSV_FILENAME_ARIMA}'...")
        try:
            num_test_points = len(test_data)
            padded_arima_preds = ([np.nan] * (num_test_points - len(arima_predictions))) + arima_predictions
            padded_arima_preds = padded_arima_preds[:num_test_points]
            
            dates_out = test_data.index
            actual_prices_out = test_data['Close'].values
            benchmark_out = (benchmark_cumulative_returns + [np.nan] * num_test_points)[:num_test_points]
            arima_ret_out = (arima_portfolio_returns + [np.nan] * num_test_points)[:num_test_points]

            results_df = pd.DataFrame({
                'Actual_Close': actual_prices_out,
                'Benchmark_Cumulative_Return': benchmark_out,
                f'ARIMA{best_order_arima}_Cumulative_Return': arima_ret_out,
                f'ARIMA{best_order_arima}_Prediction': padded_arima_preds,
            }, index=dates_out)
            results_df.index.name = 'Date'
            results_df.to_csv(OUTPUT_CSV_FILENAME_ARIMA)
            print(f"  Đã lưu kết quả vào '{OUTPUT_CSV_FILENAME_ARIMA}'.")
        except Exception as e_csv: print(f"Lỗi xuất CSV: {e_csv}"); traceback.print_exc()


    print("\n--- Chương trình ARIMA hoàn tất ---")

if __name__ == "__main__":
    try:
        main_arima()
    except Exception as e_global:
        print(f"\nCRITICAL GLOBAL ERROR in main_arima(): {e_global}"); traceback.print_exc()
