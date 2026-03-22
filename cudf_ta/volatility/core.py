# -*- coding: utf-8 -*-
"""
Volatility Indicators - All GPU-accelerated via cuDF
"""

from typing import Any, Optional, Tuple
import numpy as np

try:
    from cudf import Series
    from cudf import DataFrame
except ImportError:
    from pandas import Series, DataFrame

from cudf_ta.utils import verify_series, get_offset, non_zero_range


def atr(
    high: Series,
    low: Series,
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Average True Range (ATR)

    Calculation:
        tr1 = high - low
        tr2 = |high - close.shift()|
        tr3 = |low - close.shift()|
        tr = max(tr1, tr2, tr3)
        atr = tr.ewm(alpha=1/length).mean()

    Args:
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Series of 'close' prices
        length: Period. Default: 14
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with ATR values
    """
    length = int(length) if length and length > 0 else 14

    high = verify_series(high, length)
    low = verify_series(low, length)
    close = verify_series(close, length)
    offset = get_offset(offset)

    if high is None or low is None or close is None:
        return None

    # Calculate True Range components
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()

    # True Range is the max of the three
    tr = tr1.combine(tr2, np.maximum).combine(tr3, np.maximum)

    # Calculate ATR using Wilder's smoothing
    atr_values = tr.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()

    # Apply offset
    if offset != 0:
        atr_values = atr_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        atr_values = atr_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            atr_values = atr_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            atr_values = atr_values.bfill()

    atr_values.name = f"ATR_{length}"
    atr_values.category = "volatility"

    return atr_values


def natr(
    high: Series,
    low: Series,
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Normalized Average True Range (NATR)

    Calculation:
        NATR = ATR / close * 100

    Args:
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Series of 'close' prices
        length: Period. Default: 14
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with NATR values (percentage)
    """
    length = int(length) if length and length > 0 else 14

    high = verify_series(high, length)
    low = verify_series(low, length)
    close = verify_series(close, length)
    offset = get_offset(offset)

    if high is None or low is None or close is None:
        return None

    # Calculate ATR first
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = tr1.combine(tr2, np.maximum).combine(tr3, np.maximum)
    atr_values = tr.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()

    # Normalize by close price
    natr_values = 100 * atr_values / close

    # Apply offset
    if offset != 0:
        natr_values = natr_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        natr_values = natr_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            natr_values = natr_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            natr_values = natr_values.bfill()

    natr_values.name = f"NATR_{length}"
    natr_values.category = "volatility"

    return natr_values


def bbands(
    close: Series,
    length: Optional[int] = None,
    std: Optional[float] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[DataFrame]:
    """
    Bollinger Bands

    Calculation:
        middle = close.rolling(length).mean()
        std_dev = close.rolling(length).std()
        upper = middle + std * std_dev
        lower = middle - std * std_dev
        bandwidth = (upper - lower) / middle
        percent = (close - lower) / (upper - lower)

    Args:
        close: Series of 'close' prices
        length: Period. Default: 20
        std: Standard deviation multiplier. Default: 2.0
        offset: How many periods to offset the result. Default: 0

    Returns:
        DataFrame with BBL (lower), BBM (middle), BBU (upper), BBB (bandwidth), BBP (percent) columns
    """
    length = int(length) if length and length > 0 else 20
    std = float(std) if std else 2.0

    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate middle band (SMA)
    middle = close.rolling(window=length, min_periods=length).mean()

    # Calculate standard deviation
    std_dev = close.rolling(window=length, min_periods=length).std()

    # Calculate upper and lower bands
    upper = middle + std * std_dev
    lower = middle - std * std_dev

    # Calculate bandwidth and percent
    bandwidth = 100 * (upper - lower) / middle

    # Avoid division by zero for percent calculation
    band_range = upper - lower
    band_range = band_range.replace(0, np.nan)
    percent = (close - lower) / band_range

    # Apply offset
    if offset != 0:
        lower = lower.shift(offset)
        middle = middle.shift(offset)
        upper = upper.shift(offset)
        bandwidth = bandwidth.shift(offset)
        percent = percent.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        lower = lower.fillna(kwargs["fillna"])
        middle = middle.fillna(kwargs["fillna"])
        upper = upper.fillna(kwargs["fillna"])
        bandwidth = bandwidth.fillna(kwargs["fillna"])
        percent = percent.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            lower = lower.ffill()
            middle = middle.ffill()
            upper = upper.ffill()
            bandwidth = bandwidth.ffill()
            percent = percent.ffill()
        elif kwargs["fill_method"] == "bfill":
            lower = lower.bfill()
            middle = middle.bfill()
            upper = upper.bfill()
            bandwidth = bandwidth.bfill()
            percent = percent.bfill()

    # Create result DataFrame
    result = DataFrame(
        {
            f"BBL_{length}_{std}": lower,
            f"BBM_{length}_{std}": middle,
            f"BBU_{length}_{std}": upper,
            f"BBB_{length}_{std}": bandwidth,
            f"BBP_{length}_{std}": percent,
        }
    )

    result.category = "volatility"

    return result


def kc(
    high: Series,
    low: Series,
    close: Series,
    length: Optional[int] = None,
    scalar: Optional[float] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[DataFrame]:
    """
    Keltner Channels

    Calculation:
        middle = EMA(close, length)
        atr_val = ATR(high, low, close, length)
        upper = middle + scalar * atr_val
        lower = middle - scalar * atr_val

    Args:
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Series of 'close' prices
        length: Period. Default: 20
        scalar: ATR multiplier. Default: 2.0
        offset: How many periods to offset the result. Default: 0

    Returns:
        DataFrame with KCLe (lower), KCB (middle), KCBe (upper) columns
    """
    length = int(length) if length and length > 0 else 20
    scalar = float(scalar) if scalar else 2.0

    high = verify_series(high, length)
    low = verify_series(low, length)
    close = verify_series(close, length)
    offset = get_offset(offset)

    if high is None or low is None or close is None:
        return None

    # Calculate middle band (EMA)
    middle = close.ewm(span=length, adjust=False).mean()

    # Calculate ATR
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = tr1.combine(tr2, np.maximum).combine(tr3, np.maximum)
    atr_val = tr.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()

    # Calculate upper and lower channels
    upper = middle + scalar * atr_val
    lower = middle - scalar * atr_val

    # Apply offset
    if offset != 0:
        lower = lower.shift(offset)
        middle = middle.shift(offset)
        upper = upper.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        lower = lower.fillna(kwargs["fillna"])
        middle = middle.fillna(kwargs["fillna"])
        upper = upper.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            lower = lower.ffill()
            middle = middle.ffill()
            upper = upper.ffill()
        elif kwargs["fill_method"] == "bfill":
            lower = lower.bfill()
            middle = middle.bfill()
            upper = upper.bfill()

    # Create result DataFrame
    result = DataFrame(
        {
            f"KCLe_{length}_{scalar}": lower,
            f"KCB_{length}_{scalar}": middle,
            f"KCBe_{length}_{scalar}": upper,
        }
    )

    result.category = "volatility"

    return result
