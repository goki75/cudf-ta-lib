# -*- coding: utf-8 -*-
"""
Example usage of cudf-ta-lib
Demonstrates both pandas and cuDF workflows
"""

import numpy as np
import pandas as pd

# Try to import cuDF
try:
    import cudf

    CUDF_AVAILABLE = True
    print("cuDF is available - GPU acceleration enabled!")
except ImportError:
    CUDF_AVAILABLE = False
    print("cuDF not available - falling back to pandas (CPU mode)")

# Import cudf-ta
import cudf_ta as ta


def generate_sample_data(n=1000):
    """Generate sample OHLCV data"""
    np.random.seed(42)

    # Generate trending data with some noise
    trend = np.cumsum(np.random.randn(n) * 0.2) + 100

    data = {
        "timestamp": pd.date_range("2023-01-01", periods=n, freq="1min"),
        "open": trend - 0.5 + np.random.randn(n) * 0.5,
        "high": trend + 1.5 + np.random.randn(n) * 0.5,
        "low": trend - 1.5 + np.random.randn(n) * 0.5,
        "close": trend + np.random.randn(n) * 0.5,
        "volume": np.random.randint(1000000, 10000000, n),
    }

    return pd.DataFrame(data)


def example_pandas_workflow():
    """Example using pandas DataFrames"""
    print("\n" + "=" * 60)
    print("PANDAS WORKFLOW EXAMPLE")
    print("=" * 60)

    # Generate data
    df = generate_sample_data(1000)
    print(f"\nGenerated {len(df)} rows of sample data")
    print(f"Columns: {list(df.columns)}")

    # Calculate indicators
    print("\n--- Calculating Moving Averages ---")
    df["sma_20"] = df.ta.sma(length=20)
    df["ema_20"] = df.ta.ema(length=20)
    df["dema_20"] = df.ta.dema(length=20)

    print("--- Calculating Momentum Indicators ---")
    df["rsi_14"] = df.ta.rsi(length=14)
    macd_df = df.ta.macd()
    df = pd.concat([df, macd_df], axis=1)

    print("--- Calculating Volatility Indicators ---")
    df["atr_14"] = df.ta.atr(length=14)
    bbands_df = df.ta.bbands(length=20)
    df = pd.concat([df, bbands_df], axis=1)

    print("--- Calculating Volume Indicators ---")
    df["obv"] = df.ta.obv()
    df["cmf_20"] = df.ta.cmf(length=20)

    print("--- Calculating Trend Indicators ---")
    adx_df = df.ta.adx(length=14)
    df = pd.concat([df, adx_df], axis=1)

    print("\n--- Results Summary ---")
    print(f"Total columns: {len(df.columns)}")
    print(f"\nLast 5 rows of key indicators:")
    key_cols = ["close", "sma_20", "rsi_14", "atr_14", "OBV"]
    print(df[key_cols].tail())

    return df


def example_cudf_workflow():
    """Example using cuDF DataFrames (GPU-accelerated)"""
    if not CUDF_AVAILABLE:
        print("\n" + "=" * 60)
        print("SKIPPING CUDF WORKFLOW (cuDF not available)")
        print("=" * 60)
        return None

    print("\n" + "=" * 60)
    print("CUDF WORKFLOW EXAMPLE (GPU-ACCELERATED)")
    print("=" * 60)

    # Generate data
    pdf = generate_sample_data(10000)  # Larger dataset for GPU
    df = cudf.from_pandas(pdf)
    print(f"\nGenerated {len(df)} rows of sample data on GPU")

    # Calculate indicators - all operations happen on GPU!
    print("\n--- Calculating Moving Averages (GPU) ---")
    df["sma_20"] = df.ta.sma(length=20)
    df["ema_20"] = df.ta.ema(length=20)
    df["dema_20"] = df.ta.dema(length=20)

    print("--- Calculating Momentum Indicators (GPU) ---")
    df["rsi_14"] = df.ta.rsi(length=14)
    macd_df = df.ta.macd()
    for col in macd_df.columns:
        df[col] = macd_df[col]

    print("--- Calculating Volatility Indicators (GPU) ---")
    df["atr_14"] = df.ta.atr(length=14)
    bbands_df = df.ta.bbands(length=20)
    for col in bbands_df.columns:
        df[col] = bbands_df[col]

    print("--- Calculating Volume Indicators (GPU) ---")
    df["obv"] = df.ta.obv()
    df["cmf_20"] = df.ta.cmf(length=20)

    print("\n--- Results Summary ---")
    print(f"Total columns: {len(df.columns)}")

    # Convert back to pandas for display
    result_pdf = df.to_pandas()
    print(f"\nLast 5 rows of key indicators:")
    key_cols = ["close", "sma_20", "rsi_14", "atr_14", "OBV"]
    print(result_pdf[key_cols].tail())

    return df


def example_strategy():
    """Example of using multiple indicators together"""
    print("\n" + "=" * 60)
    print("STRATEGY EXAMPLE: TREND FOLLOWING")
    print("=" * 60)

    df = generate_sample_data(500)

    # Define trend following strategy
    print("\n--- Strategy Components ---")
    print("1. Price above 50-day SMA (long-term trend)")
    print("2. RSI between 40-70 (avoid overbought/oversold)")
    print("3. ADX > 25 (strong trend)")

    # Calculate components
    df["sma_50"] = df.ta.sma(length=50)
    df["rsi_14"] = df.ta.rsi(length=14)
    adx_df = df.ta.adx(length=14)
    df["adx"] = adx_df.iloc[:, 0]  # First column is ADX

    # Generate signals
    df["signal"] = 0
    df.loc[
        (df["close"] > df["sma_50"])
        & (df["rsi_14"] > 40)
        & (df["rsi_14"] < 70)
        & (df["adx"] > 25),
        "signal",
    ] = 1  # Long signal

    print("\n--- Signal Statistics ---")
    print(f"Total long signals: {(df['signal'] == 1).sum()}")
    print(f"Signal percentage: {(df['signal'] == 1).mean() * 100:.2f}%")

    # Calculate returns
    df["returns"] = df["close"].pct_change()
    df["strategy_returns"] = df["signal"].shift(1) * df["returns"]

    cumulative_returns = (1 + df["strategy_returns"].fillna(0)).cumprod()
    total_return = cumulative_returns.iloc[-1] - 1

    print(f"\nStrategy total return: {total_return * 100:.2f}%")
    print(
        f"Buy and hold return: {(df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100:.2f}%"
    )

    return df


def example_performance_comparison():
    """Compare performance between pandas and cuDF"""
    print("\n" + "=" * 60)
    print("PERFORMANCE COMPARISON")
    print("=" * 60)

    import time

    sizes = [1000, 10000, 100000]

    for size in sizes:
        print(f"\n--- Dataset size: {size} rows ---")

        # Generate data
        pdf = generate_sample_data(size)

        # Pandas timing
        start = time.time()
        _ = pdf.ta.sma(length=20)
        _ = pdf.ta.rsi(length=14)
        _ = pdf.ta.macd()
        _ = pdf.ta.bbands(length=20)
        _ = pdf.ta.atr(length=14)
        pandas_time = time.time() - start
        print(f"Pandas time: {pandas_time:.4f}s")

        # cuDF timing (if available)
        if CUDF_AVAILABLE:
            cdf = cudf.from_pandas(pdf)
            start = time.time()
            _ = cdf.ta.sma(length=20)
            _ = cdf.ta.rsi(length=14)
            _ = cdf.ta.macd()
            _ = cdf.ta.bbands(length=20)
            _ = cdf.ta.atr(length=14)
            cudf_time = time.time() - start
            print(f"cuDF time: {cudf_time:.4f}s")
            print(f"Speedup: {pandas_time / cudf_time:.1f}x")
        else:
            print("cuDF not available for comparison")


if __name__ == "__main__":
    # Run examples
    example_pandas_workflow()
    example_cudf_workflow()
    example_strategy()
    example_performance_comparison()

    print("\n" + "=" * 60)
    print("All examples completed successfully!")
    print("=" * 60)
