import pandas as pd
import numpy as np
import time
import psutil

def generate_synthetic_data(num_rows):
    """Generates synthetic time series data."""
    dates = pd.date_range(start='2023-01-01', periods=num_rows, freq='S')
    data = np.random.randn(num_rows)
    return pd.DataFrame({'timestamp': dates, 'value': data})

def resample_and_aggregate(df, freq='1Min'):
    """Resamples the data and aggregates using mean."""
    df = df.set_index('timestamp')
    resampled_df = df.resample(freq).mean()
    return resampled_df

def rolling_window_statistics(df, window='5Min'):
    """Calculates rolling window statistics (mean and std)."""
    rolling_mean = df['value'].rolling(window=window).mean()
    rolling_std = df['value'].rolling(window=window).std()
    return rolling_mean, rolling_std

def detect_anomalies(df, threshold=3):
    """Detects anomalies based on z-score."""
    mean = df['value'].mean()
    std = df['value'].std()
    df['z_score'] = np.abs((df['value'] - mean) / std)
    anomalies = df[df['z_score'] > threshold]
    return anomalies

def optimize_dataframe_memory(df):
    """Reduces dataframe memory usage by downcasting numerical columns."""
    for col in df.columns:
        if df[col].dtype == 'float64':
            df[col] = pd.to_numeric(df[col], downcast='float')
        elif df[col].dtype == 'int64':
            df[col] = pd.to_numeric(df[col], downcast='integer')
    return df

if __name__ == "__main__":
    num_rows = 1000000  # Simulate a large dataset
    print(f"Generating synthetic data with {num_rows} rows...")
    start_time = time.time()
    df = generate_synthetic_data(num_rows)
    end_time = time.time()
    print(f"Data generation time: {end_time - start_time:.2f} seconds")
    print(f"Initial memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

    print("Optimizing dataframe memory...")
    start_time = time.time()
    df = optimize_dataframe_memory(df)
    end_time = time.time()
    print(f"Memory optimization time: {end_time - start_time:.2f} seconds")
    print(f"Memory usage after optimization: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

    print("Resampling and aggregating data...")
    start_time = time.time()
    resampled_df = resample_and_aggregate(df)
    end_time = time.time()
    print(f"Resampling time: {end_time - start_time:.2f} seconds")

    print("Calculating rolling window statistics...")
    start_time = time.time()
    rolling_mean, rolling_std = rolling_window_statistics(resampled_df)
    end_time = time.time()
    print(f"Rolling window calculation time: {end_time - start_time:.2f} seconds")

    print("Detecting anomalies...")
    start_time = time.time()
    anomalies = detect_anomalies(resampled_df.reset_index())
    end_time = time.time()
    print(f"Anomaly detection time: {end_time - start_time:.2f} seconds")

    print(f"Number of anomalies detected: {len(anomalies)}")
    print("Example anomalies:")
    print(anomalies.head())

    print(f"Current memory usage of the process: {psutil.Process().memory_info().rss / 1024 ** 2:.2f} MB")