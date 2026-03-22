# -*- coding: utf-8 -*-
"""
Overlap Studies - Moving Averages and Price Transforms
All indicators in this file are GPU-accelerated via cuDF
"""

from typing import Any, Optional
import numpy as np

try:
    import cudf
    from cudf import Series
except ImportError:
    from pandas import Series

from cudf_ta.utils import verify_series, get_offset, is_cudf_dataframe


def sma(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Simple Moving Average (SMA)

    Calculation:
        SMA = close.rolling(window=length).mean()

    Args:
        close: Series of 'close' prices
        length: Period for the SMA. Default: 10
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with SMA values
    """
    length = int(length) if length and length > 0 else 10
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # GPU-accelerated rolling mean
    sma_values = close.rolling(window=length, min_periods=length).mean()

    # Apply offset
    if offset != 0:
        sma_values = sma_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        sma_values = sma_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            sma_values = sma_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            sma_values = sma_values.bfill()

    sma_values.name = f"SMA_{length}"
    sma_values.category = "overlap"

    return sma_values


def ema(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Exponential Moving Average (EMA)

    Calculation:
        EMA = close.ewm(span=length, adjust=False).mean()

    Args:
        close: Series of 'close' prices
        length: Period for the EMA. Default: 10
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with EMA values
    """
    length = int(length) if length and length > 0 else 10
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    adjust = kwargs.get("adjust", False)

    # GPU-accelerated exponential weighted mean
    ema_values = close.ewm(span=length, adjust=adjust).mean()

    # Apply offset
    if offset != 0:
        ema_values = ema_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        ema_values = ema_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            ema_values = ema_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            ema_values = ema_values.bfill()

    ema_values.name = f"EMA_{length}"
    ema_values.category = "overlap"

    return ema_values


def wma(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Weighted Moving Average (WMA)

    Calculation:
        weights = [1, 2, 3, ..., length]
        WMA = sum(close * weights) / sum(weights)

    Args:
        close: Series of 'close' prices
        length: Period for the WMA. Default: 10
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with WMA values
    """
    length = int(length) if length and length > 0 else 10
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Create linear weights
    weights = np.arange(1, length + 1)

    if is_cudf_dataframe(close):
        # cuDF approach - use apply with a custom aggregation
        # Note: cuDF's rolling.apply has limitations, use manual convolution
        import cupy as cp

        close_np = close.to_numpy() if hasattr(close, "to_numpy") else close.values
        weights_cp = cp.array(weights)

        # Manual convolution for weighted moving average
        result = []
        for i in range(len(close_np)):
            if i < length - 1:
                result.append(np.nan)
            else:
                window = close_np[i - length + 1 : i + 1]
                wma_val = np.sum(window * weights) / np.sum(weights)
                result.append(wma_val)

        wma_values = close._constructor(result, index=close.index)
    else:
        # pandas approach using dot product in rolling
        def wma_func(x):
            return np.dot(x, weights) / weights.sum()

        wma_values = close.rolling(window=length).apply(wma_func, raw=True)

    # Apply offset
    if offset != 0:
        wma_values = wma_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        wma_values = wma_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            wma_values = wma_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            wma_values = wma_values.bfill()

    wma_values.name = f"WMA_{length}"
    wma_values.category = "overlap"

    return wma_values


def dema(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Double Exponential Moving Average (DEMA)

    Calculation:
        ema1 = EMA(close, length)
        ema2 = EMA(ema1, length)
        DEMA = 2 * ema1 - ema2

    Args:
        close: Series of 'close' prices
        length: Period for the EMA. Default: 10
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with DEMA values
    """
    length = int(length) if length and length > 0 else 10
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate double EMA
    ema1 = close.ewm(span=length, adjust=False).mean()
    ema2 = ema1.ewm(span=length, adjust=False).mean()

    dema_values = 2 * ema1 - ema2

    # Apply offset
    if offset != 0:
        dema_values = dema_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        dema_values = dema_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            dema_values = dema_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            dema_values = dema_values.bfill()

    dema_values.name = f"DEMA_{length}"
    dema_values.category = "overlap"

    return dema_values


def tema(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Triple Exponential Moving Average (TEMA)

    Calculation:
        ema1 = EMA(close, length)
        ema2 = EMA(ema1, length)
        ema3 = EMA(ema2, length)
        TEMA = 3 * (ema1 - ema2) + ema3

    Args:
        close: Series of 'close' prices
        length: Period for the EMA. Default: 10
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with TEMA values
    """
    length = int(length) if length and length > 0 else 10
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate triple EMA
    ema1 = close.ewm(span=length, adjust=False).mean()
    ema2 = ema1.ewm(span=length, adjust=False).mean()
    ema3 = ema2.ewm(span=length, adjust=False).mean()

    tema_values = 3 * (ema1 - ema2) + ema3

    # Apply offset
    if offset != 0:
        tema_values = tema_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        tema_values = tema_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            tema_values = tema_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            tema_values = tema_values.bfill()

    tema_values.name = f"TEMA_{length}"
    tema_values.category = "overlap"

    return tema_values
