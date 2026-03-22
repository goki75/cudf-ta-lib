# -*- coding: utf-8 -*-
"""
Momentum Indicators - All GPU-accelerated via cuDF
"""

from typing import Any, Optional, Tuple
import numpy as np

try:
    from cudf import Series
except ImportError:
    from pandas import Series

from cudf_ta.utils import verify_series, get_offset, non_zero_range


def rsi(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Relative Strength Index (RSI)

    Calculation:
        delta = close.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)

        avg_gain = gain.ewm(alpha=1/length).mean()
        avg_loss = loss.ewm(alpha=1/length).mean()

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

    Args:
        close: Series of 'close' prices
        length: RSI period. Default: 14
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with RSI values (0-100)
    """
    length = int(length) if length and length > 0 else 14
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate price changes
    delta = close.diff()

    # Separate gains and losses
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    # Calculate average gain and loss using Wilder's smoothing
    alpha = 1.0 / length
    avg_gain = gain.ewm(alpha=alpha, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=alpha, min_periods=length, adjust=False).mean()

    # Calculate RS and RSI
    rs = avg_gain / avg_loss
    rsi_values = 100 - (100 / (1 + rs))

    # Apply offset
    if offset != 0:
        rsi_values = rsi_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        rsi_values = rsi_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            rsi_values = rsi_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            rsi_values = rsi_values.bfill()

    rsi_values.name = f"RSI_{length}"
    rsi_values.category = "momentum"

    return rsi_values


def macd(
    close: Series,
    fast: Optional[int] = None,
    slow: Optional[int] = None,
    signal: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Moving Average Convergence Divergence (MACD)

    Calculation:
        fast_ema = EMA(close, fast)
        slow_ema = EMA(close, slow)
        macd = fast_ema - slow_ema
        signal = EMA(macd, signal)
        histogram = macd - signal

    Args:
        close: Series of 'close' prices
        fast: Fast EMA period. Default: 12
        slow: Slow EMA period. Default: 26
        signal: Signal EMA period. Default: 9
        offset: How many periods to offset the result. Default: 0

    Returns:
        DataFrame with MACD, MACD Signal, and MACD Histogram columns
    """
    fast = int(fast) if fast and fast > 0 else 12
    slow = int(slow) if slow and slow > 0 else 26
    signal = int(signal) if signal and signal > 0 else 9

    if fast > slow:
        fast, slow = slow, fast

    close = verify_series(close, max(fast, slow, signal))
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate MACD components
    fast_ema = close.ewm(span=fast, adjust=False).mean()
    slow_ema = close.ewm(span=slow, adjust=False).mean()

    macd_line = fast_ema - slow_ema
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line

    # Apply offset
    if offset != 0:
        macd_line = macd_line.shift(offset)
        signal_line = signal_line.shift(offset)
        histogram = histogram.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        macd_line = macd_line.fillna(kwargs["fillna"])
        signal_line = signal_line.fillna(kwargs["fillna"])
        histogram = histogram.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            macd_line = macd_line.ffill()
            signal_line = signal_line.ffill()
            histogram = histogram.ffill()
        elif kwargs["fill_method"] == "bfill":
            macd_line = macd_line.bfill()
            signal_line = signal_line.bfill()
            histogram = histogram.bfill()

    # Create result DataFrame
    try:
        import cudf

        if isinstance(close, cudf.Series):
            result = cudf.DataFrame(
                {
                    f"MACD_{fast}_{slow}_{signal}": macd_line,
                    f"MACDh_{fast}_{slow}_{signal}": histogram,
                    f"MACDs_{fast}_{slow}_{signal}": signal_line,
                }
            )
        else:
            raise ImportError
    except ImportError:
        from pandas import DataFrame

        result = DataFrame(
            {
                f"MACD_{fast}_{slow}_{signal}": macd_line,
                f"MACDh_{fast}_{slow}_{signal}": histogram,
                f"MACDs_{fast}_{slow}_{signal}": signal_line,
            }
        )

    result.category = "momentum"

    return result


def stoch(
    high: Series,
    low: Series,
    close: Series,
    k: Optional[int] = None,
    d: Optional[int] = None,
    smooth_k: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Stochastic Oscillator

    Calculation:
        lowest_low = low.rolling(k).min()
        highest_high = high.rolling(k).max()

        %K = 100 * (close - lowest_low) / (highest_high - lowest_low)
        %D = %K.rolling(d).mean()

    Args:
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Series of 'close' prices
        k: %K period. Default: 14
        d: %D period. Default: 3
        smooth_k: Smoothing for %K. Default: 3
        offset: How many periods to offset the result. Default: 0

    Returns:
        DataFrame with %K and %D columns
    """
    k = int(k) if k and k > 0 else 14
    d = int(d) if d and d > 0 else 3
    smooth_k = int(smooth_k) if smooth_k and smooth_k > 0 else 3

    high = verify_series(high, k)
    low = verify_series(low, k)
    close = verify_series(close, k)
    offset = get_offset(offset)

    if high is None or low is None or close is None:
        return None

    # Calculate Stochastic components
    lowest_low = low.rolling(window=k, min_periods=k).min()
    highest_high = high.rolling(window=k, min_periods=k).max()

    # Avoid division by zero
    diff = non_zero_range(highest_high, lowest_low)

    # Calculate %K
    stoch_k = 100 * (close - lowest_low) / diff

    # Clip to valid range 0-100
    stoch_k = stoch_k.clip(0, 100)

    # Smooth %K
    if smooth_k > 1:
        stoch_k = stoch_k.rolling(window=smooth_k, min_periods=smooth_k).mean()

    # Calculate %D
    stoch_d = stoch_k.rolling(window=d, min_periods=d).mean()

    # Apply offset
    if offset != 0:
        stoch_k = stoch_k.shift(offset)
        stoch_d = stoch_d.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        stoch_k = stoch_k.fillna(kwargs["fillna"])
        stoch_d = stoch_d.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            stoch_k = stoch_k.ffill()
            stoch_d = stoch_d.ffill()
        elif kwargs["fill_method"] == "bfill":
            stoch_k = stoch_k.bfill()
            stoch_d = stoch_d.bfill()

    # Create result DataFrame
    try:
        import cudf

        if isinstance(close, cudf.Series):
            result = cudf.DataFrame(
                {
                    f"STOCHk_{k}_{d}_{smooth_k}": stoch_k,
                    f"STOCHd_{k}_{d}_{smooth_k}": stoch_d,
                }
            )
        else:
            raise ImportError
    except ImportError:
        from pandas import DataFrame

        result = DataFrame(
            {
                f"STOCHk_{k}_{d}_{smooth_k}": stoch_k,
                f"STOCHd_{k}_{d}_{smooth_k}": stoch_d,
            }
        )

    result.category = "momentum"

    return result


def willr(
    high: Series,
    low: Series,
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Williams %R

    Calculation:
        highest_high = high.rolling(length).max()
        lowest_low = low.rolling(length).min()

        %R = -100 * (highest_high - close) / (highest_high - lowest_low)

    Args:
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Series of 'close' prices
        length: Period. Default: 14
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with Williams %R values (-100 to 0)
    """
    length = int(length) if length and length > 0 else 14

    high = verify_series(high, length)
    low = verify_series(low, length)
    close = verify_series(close, length)
    offset = get_offset(offset)

    if high is None or low is None or close is None:
        return None

    # Calculate Williams %R
    highest_high = high.rolling(window=length, min_periods=length).max()
    lowest_low = low.rolling(window=length, min_periods=length).min()

    diff = non_zero_range(highest_high, lowest_low)

    willr_values = -100 * (highest_high - close) / diff

    # Clip to valid range -100 to 0
    willr_values = willr_values.clip(-100, 0)

    # Apply offset
    if offset != 0:
        willr_values = willr_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        willr_values = willr_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            willr_values = willr_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            willr_values = willr_values.bfill()

    willr_values.name = f"WILLR_{length}"
    willr_values.category = "momentum"

    return willr_values


def cci(
    high: Series,
    low: Series,
    close: Series,
    length: Optional[int] = None,
    c: Optional[float] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Commodity Channel Index (CCI)

    Calculation:
        tp = (high + low + close) / 3
        sma_tp = tp.rolling(length).mean()
        mean_dev = mean(|tp - sma_tp|)
        cci = (tp - sma_tp) / (c * mean_dev)

    Args:
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Series of 'close' prices
        length: Period. Default: 14
        c: Constant. Default: 0.015
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with CCI values
    """
    length = int(length) if length and length > 0 else 14
    c = float(c) if c else 0.015

    high = verify_series(high, length)
    low = verify_series(low, length)
    close = verify_series(close, length)
    offset = get_offset(offset)

    if high is None or low is None or close is None:
        return None

    # Calculate typical price
    tp = (high + low + close) / 3

    # Calculate SMA of typical price
    sma_tp = tp.rolling(window=length, min_periods=length).mean()

    # Calculate mean deviation
    mean_dev = (tp - sma_tp).abs().rolling(window=length, min_periods=length).mean()

    # Avoid division by zero
    mean_dev = mean_dev.replace(0, np.nan)

    # Calculate CCI
    cci_values = (tp - sma_tp) / (c * mean_dev)

    # Apply offset
    if offset != 0:
        cci_values = cci_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        cci_values = cci_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            cci_values = cci_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            cci_values = cci_values.bfill()

    cci_values.name = f"CCI_{length}_{c}"
    cci_values.category = "momentum"

    return cci_values
