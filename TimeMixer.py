
import json
import os
import random
import string
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tqdm import tqdm
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
from absl import logging

# ==============================================================================
# PHẦN 0: CẤU HÌNH
# ==============================================================================
class Config:
    DATA_PATH = r'C:\Users\Dell\Downloads\AXISBANK.csv'
    DATETIME_COL = 'Date'
    TS_COLS = ['Close']
    NUM_COV_COLS = [] 
    
    HIST_LEN = 14
    PRED_LEN = 1
    
    TRAIN_EPOCHS = 30
    PATIENCE = 5
    BATCH_SIZE = 512
    LEARNING_RATE = 3e-4
    EPOCH_LEN = 200
    
    NUM_LAYERS = 2
    HIDDEN_SIZE = 256
    DECODER_OUTPUT_DIM = 16
    FINAL_DECODER_HIDDEN = 64
    DROPOUT_RATE = 0.3
    LAYER_NORM = True
    
    RANDOM_SEED = 42
    NORMALIZE = True

# ==============================================================================
# PHẦN 1: DATA LOADER (Không cần thay đổi)
# ==============================================================================
class TimeSeriesdata:
    def __init__(self, config):
        self.config = config
        self._read_data()

    def _read_data(self):
        logging.info('Reading data from %s', self.config.DATA_PATH)
        df = pd.read_csv(self.config.DATA_PATH)
        df.columns = [col.strip().lower() for col in df.columns]
        datetime_col = self.config.DATETIME_COL.lower()
        ts_cols = [col.lower() for col in self.config.TS_COLS]
        num_cov_cols = [col.lower() for col in self.config.NUM_COV_COLS]
        numeric_cols = ts_cols + num_cov_cols
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df[datetime_col] = pd.to_datetime(df[datetime_col], errors='coerce')
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        initial_rows = len(df)
        df.dropna(subset=[datetime_col] + numeric_cols, inplace=True)
        if len(df) < initial_rows:
            logging.warning(f"Removed {initial_rows - len(df)} rows due to missing values.")
        df.reset_index(drop=True, inplace=True)
        
        total_size = len(df)
        self.train_range = [0, int(total_size * 0.8)]
        self.val_range = [self.train_range[1], self.train_range[1] + int(total_size * 0.1)]
        self.test_range = [self.val_range[1], total_size]

        self.datetime = df[datetime_col]
        self.day_of_week = self.datetime.dt.dayofweek.to_numpy(dtype=np.float32)
        self.day_of_month = self.datetime.dt.day.to_numpy(dtype=np.float32)
        self.day_of_year = self.datetime.dt.dayofyear.to_numpy(dtype=np.float32)
        self.month = self.datetime.dt.month.to_numpy(dtype=np.float32)
        self.week_of_year = self.datetime.dt.isocalendar().week.to_numpy(dtype=np.float32)
        
        self.num_cov_data = df[num_cov_cols].to_numpy(dtype=np.float32) if num_cov_cols else np.array([[] for _ in range(len(df))])
        self.ts_data = df[ts_cols].to_numpy(dtype=np.float32)
        self.num_ts = self.ts_data.shape[1]
        
        train_ts = self.ts_data[self.train_range[0]:self.train_range[1]]
        self.mase_denominator = np.mean(np.abs(train_ts[1:] - train_ts[:-1]), axis=0)

        if self.config.NORMALIZE: self._normalize_data()

        if self.config.EPOCH_LEN:
            self.epoch_len = self.config.EPOCH_LEN
        else:
            num_train_samples = self.train_range[1] - self.train_range[0] - self.config.HIST_LEN - self.config.PRED_LEN + 1
            self.epoch_len = max(1, num_train_samples // self.config.BATCH_SIZE)

    def _normalize_data(self):
        ts_train = self.ts_data[self.train_range[0] : self.train_range[1]]
        self.ts_mean = np.mean(ts_train, axis=0)
        self.ts_std = np.std(ts_train, axis=0)
        self.ts_std[self.ts_std < 1e-8] = 1.0
        self.ts_data = (self.ts_data - self.ts_mean) / self.ts_std
        if self.config.NUM_COV_COLS:
            num_cov_train = self.num_cov_data[self.train_range[0] : self.train_range[1]]
            self.num_cov_mean = np.mean(num_cov_train, axis=0)
            self.num_cov_std = np.std(num_cov_train, axis=0)
            self.num_cov_std[self.num_cov_std < 1e-8] = 1.0
            self.num_cov_data = (self.num_cov_data - self.num_cov_mean) / self.num_cov_std

    def _create_full_dataset(self, start, end):
        max_end = end - self.config.HIST_LEN - self.config.PRED_LEN + 1
        indices = np.arange(start, max_end)
        hist_indices = indices[:, None] + np.arange(self.config.HIST_LEN)
        pred_indices = indices[:, None] + np.arange(self.config.HIST_LEN, self.config.HIST_LEN + self.config.PRED_LEN)
        past_ts = self.ts_data[hist_indices].squeeze(axis=-1)
        y_true = self.ts_data[pred_indices].squeeze(axis=-1)
        time_feats = np.stack([self.day_of_week, self.day_of_month, self.day_of_year, self.month, self.week_of_year], axis=-1)
        past_feats = time_feats[hist_indices]
        future_feats = time_feats[pred_indices]
        past_cf = self.num_cov_data[hist_indices]
        future_cf = self.num_cov_data[pred_indices]
        ts_idx = np.zeros(len(past_ts), dtype=np.int32)
        return (past_ts, y_true, past_feats, future_feats, past_cf, future_cf, ts_idx)

    def train_gen(self):
        max_start_idx = self.train_range[1] - self.config.HIST_LEN - self.config.PRED_LEN
        time_feats_all = np.stack([self.day_of_week, self.day_of_month, self.day_of_year, self.month, self.week_of_year], axis=-1)
        
        for _ in range(self.epoch_len):
            start_idx_batch = np.random.randint(self.train_range[0], max_start_idx, size=self.config.BATCH_SIZE)
            hist_idx_batch = start_idx_batch[:, None] + np.arange(self.config.HIST_LEN)
            pred_idx_batch = start_idx_batch[:, None] + np.arange(self.config.HIST_LEN, self.config.HIST_LEN + self.config.PRED_LEN)
            ts_idx = 0 
            
            yield (
                self.ts_data[hist_idx_batch, ts_idx],
                time_feats_all[hist_idx_batch],
                self.num_cov_data[hist_idx_batch],
                self.ts_data[pred_idx_batch, ts_idx],
                time_feats_all[pred_idx_batch],
                self.num_cov_data[pred_idx_batch],
                np.full(self.config.BATCH_SIZE, ts_idx, dtype=np.int32)
            )

    def tf_dataset(self, mode='train'):
        num_num_cov = len(self.config.NUM_COV_COLS)
        if mode == 'train':
            output_signature = (
                tf.TensorSpec(shape=(None, self.config.HIST_LEN), dtype=tf.float32),
                tf.TensorSpec(shape=(None, self.config.HIST_LEN, 5), dtype=tf.float32),
                tf.TensorSpec(shape=(None, self.config.HIST_LEN, num_num_cov), dtype=tf.float32),
                tf.TensorSpec(shape=(None, self.config.PRED_LEN), dtype=tf.float32),
                tf.TensorSpec(shape=(None, self.config.PRED_LEN, 5), dtype=tf.float32),
                tf.TensorSpec(shape=(None, self.config.PRED_LEN, num_num_cov), dtype=tf.float32),
                tf.TensorSpec(shape=(None,), dtype=tf.int32),
            )
            dataset = tf.data.Dataset.from_generator(self.train_gen, output_signature=output_signature)
            return dataset.prefetch(tf.data.AUTOTUNE)
        else:
            data_range = self.val_range if mode == 'val' else self.test_range
            past_ts, y_true, past_feats, future_feats, past_cf, future_cf, ts_idx = self._create_full_dataset(data_range[0], data_range[1])
            dataset = tf.data.Dataset.from_tensor_slices((past_ts, y_true, past_feats, future_feats, past_cf, future_cf, ts_idx))
            return dataset.batch(self.config.BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    def __len__(self):
        return self.epoch_len

# ==============================================================================
# PHẦN 2: MODELS
# ==============================================================================
class ResidualBlock(keras.layers.Layer):
    def __init__(self, hidden_dims, config):
        super(ResidualBlock, self).__init__()
        self.dense1 = keras.layers.Dense(hidden_dims, activation='relu')
        self.dense2 = keras.layers.Dense(hidden_dims)
        self.dropout = keras.layers.Dropout(config.DROPOUT_RATE)
        self.layer_norm = config.LAYER_NORM
        if self.layer_norm: self.ln_layer = keras.layers.LayerNormalization()

    def call(self, inputs, training=False):
        x = self.dense1(inputs)
        x = self.dense2(x)
        x = self.dropout(x, training=training)
        if self.layer_norm: return self.ln_layer(x + inputs)
        return x + inputs

class TideModel(keras.Model):
    def __init__(self, config):
        super(TideModel, self).__init__()
        self.config = config
        self.pred_len = config.PRED_LEN # SỬA LỖI: Lấy pred_len từ config
        self.decoder_output_dim = config.DECODER_OUTPUT_DIM
        
        self.encoder = keras.Sequential(
            [keras.layers.Dense(config.HIDDEN_SIZE, activation='relu')] +
            [ResidualBlock(config.HIDDEN_SIZE, config) for _ in range(config.NUM_LAYERS)]
        )
        self.temporal_decoder_dense = keras.layers.Dense(config.DECODER_OUTPUT_DIM * self.pred_len)
        self.final_decoder = keras.Sequential([
            keras.layers.Dense(config.FINAL_DECODER_HIDDEN, activation='relu'),
            keras.layers.Dense(1)
        ])

    def call(self, inputs, training=False):
        past_data, future_features, _ = inputs
        past_ts, past_feats, past_cf = past_data
        future_feats, future_cf = future_features
        past_ts_expanded = tf.expand_dims(past_ts, axis=-1)
        encoder_input = tf.concat([past_ts_expanded, past_feats, past_cf], axis=-1)
        encoder_output = self.encoder(encoder_input, training=training)
        encoder_output = tf.reduce_mean(encoder_output, axis=1)
        current_batch_size = tf.shape(future_feats)[0]
        decoder_input = tf.concat([future_feats, future_cf], axis=-1)
        decoder_input_flat = tf.reshape(decoder_input, [current_batch_size, -1])
        temporal_dense_output = self.temporal_decoder_dense(decoder_input_flat)
        temporal_features = tf.reshape(
            temporal_dense_output, [current_batch_size, self.pred_len, self.decoder_output_dim]
        )
        static_features = tf.expand_dims(encoder_output, 1)
        static_features = tf.tile(static_features, [1, self.pred_len, 1])
        final_input = tf.concat([static_features, temporal_features], axis=-1)
        final_output = self.final_decoder(final_input, training=training)
        return tf.squeeze(final_output, axis=-1)
        
# ==============================================================================
# PHẦN 3: CÁC HÀM TIỆN ÍCH VÀ HUẤN LUYỆN CHÍNH
# ==============================================================================

def eval_model(model, dtl, mode):
    all_y_pred, all_y_true = [], []
    dataset = dtl.tf_dataset(mode)

    for batch in tqdm(dataset, desc=f"Evaluating on {mode} set", leave=False):
        past_ts, y_true, past_feats, future_feats, past_cf, future_cf, ts_idx = batch
        model_inputs = ((past_ts, past_feats, past_cf), (future_feats, future_cf), ts_idx)
        y_pred = model(model_inputs, training=False)

        if dtl.config.NORMALIZE:
            y_pred = y_pred * dtl.ts_std[0] + dtl.ts_mean[0]
            y_true = y_true * dtl.ts_std[0] + dtl.ts_mean[0]

        all_y_pred.append(y_pred.numpy())
        all_y_true.append(y_true.numpy())

    all_y_pred = np.concatenate(all_y_pred)
    all_y_true = np.concatenate(all_y_true)
    
    mae = np.mean(np.abs(all_y_pred - all_y_true))
    rmse = np.sqrt(np.mean((all_y_pred - all_y_true)**2))
    mape = np.mean(np.abs((all_y_true - all_y_pred) / (all_y_true + 1e-8))) * 100
    r2 = r2_score(all_y_true, all_y_pred)
    mase = mae / dtl.mase_denominator[0]
    
    metrics = {'mae': mae, 'rmse': rmse, 'mape': mape, 'r2': r2, 'mase': mase}
    return metrics, (all_y_pred, all_y_true)

def plot_predictions(dtl, test_res):
    test_pred, test_true = test_res
    plt.figure(figsize=(15, 7))
    test_start_index = dtl.test_range[0] + dtl.config.HIST_LEN
    test_dates = dtl.datetime[test_start_index : test_start_index + len(test_true)]
    plt.plot(dtl.datetime, dtl.ts_data * dtl.ts_std[0] + dtl.ts_mean[0], label='Actual Price (Full History)', color='cyan', alpha=0.5)
    plt.plot(test_dates, test_true, label='Actual Value (Test Set)', color='blue')
    plt.plot(test_dates, test_pred, label='Predicted Value (Test Set)', color='red', linestyle='--')
    plt.title('AXISBANK Stock Price Prediction')
    plt.xlabel('Date')
    plt.ylabel('Price (INR)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def training():
    H = Config() 
    np.random.seed(H.RANDOM_SEED)
    tf.random.set_seed(H.RANDOM_SEED)
    
    logging.set_verbosity(logging.INFO)

    dtl = TimeSeriesdata(config=H)
    
    # SỬA LỖI: Chỉ truyền config vào hàm khởi tạo của TideModel
    model = TideModel(config=H)

    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=H.LEARNING_RATE, decay_steps=H.TRAIN_EPOCHS * len(dtl)
    )
    optimizer = keras.optimizers.Adam(learning_rate=lr_schedule)
    loss_fn = keras.losses.MeanSquaredError()

    @tf.function
    def train_step(batch):
        with tf.GradientTape() as tape:
            past_ts, past_feats, past_cf, y_true, future_feats, future_cf, ts_idx = batch
            model_inputs = ((past_ts, past_feats, past_cf), (future_feats, future_cf), ts_idx)
            y_pred = model(model_inputs, training=True)
            loss = loss_fn(y_true, y_pred)
        
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    best_loss = np.inf
    pat = 0
    best_model_weights = None
    
    for ep in range(1, H.TRAIN_EPOCHS + 1):
        logging.info(f"--- Epoch {ep}/{H.TRAIN_EPOCHS} ---")
        
        iterator = tqdm(dtl.tf_dataset(mode='train'), total=len(dtl), desc=f'Epoch {ep} Training')
        epoch_loss_metric = keras.metrics.Mean()
        
        for batch in iterator:
            loss = train_step(batch)
            epoch_loss_metric.update_state(loss)
            iterator.set_postfix(loss=epoch_loss_metric.result().numpy())

        logging.info(f"Train Loss: {epoch_loss_metric.result().numpy():.4f}")

        val_metrics, _ = eval_model(model, dtl, 'val')
        val_log_str = (
            f"Validation - RMSE: {val_metrics['rmse']:.4f} | "
            f"MAE: {val_metrics['mae']:.4f} | "
            f"MAPE: {val_metrics['mape']:.2f}%"
        )
        logging.info(val_log_str)

        if val_metrics['rmse'] < best_loss:
            best_loss = val_metrics['rmse']
            pat = 0
            logging.info('New best validation model found. Storing weights.')
            best_model_weights = model.get_weights()
        else:
            pat += 1
            if pat >= H.PATIENCE:
                logging.info('Early stopping.')
                break
    
    print("\n" + "="*80)
    print("                      FINAL EVALUATION RESULTS                      ")
    print("="*80)
    
    if best_model_weights:
        logging.info('Loading best model weights for final evaluation...')
        model.set_weights(best_model_weights)
        
        test_metrics, test_res = eval_model(model, dtl, 'test')
        
        print(f"Metrics from the best model (based on validation RMSE = {best_loss:.4f}).")
        print("\n--- METRICS ON TEST SET ---")
        print(f"  - RMSE (Root Mean Squared Error):     {test_metrics['rmse']:.4f}")
        print(f"  - MAE (Mean Absolute Error):          {test_metrics['mae']:.4f}")
        print(f"  - MAPE (Mean Absolute Percentage Error): {test_metrics['mape']:.2f}%")
        print(f"  - R-squared (R²):                     {test_metrics['r2']:.4f}")
        print(f"  - MASE (Mean Absolute Scaled Error):  {test_metrics['mase']:.4f}")
        
        last_prediction = test_res[0][-1][0]
        last_actual_value_normalized = dtl.ts_data[dtl.test_range[1]-1]
        last_actual_value = last_actual_value_normalized * dtl.ts_std[0] + dtl.ts_mean[0]
        last_date = dtl.datetime.iloc[dtl.test_range[1]-1]

        print("\n--- PREDICTION FOR NEXT DAY ---")
        print(f"  - Last Actual Close Price ({last_date.date()}): {last_actual_value[0]:.2f}")
        print(f"  - Predicted Next Day Close Price:           {last_prediction:.2f}")
        
        print("\nPlotting results...")
        plot_predictions(dtl, test_res)

    else:
        print("No best model was found. Training might have failed or did not improve.")
    print("="*80)

if __name__ == '__main__':
    training()