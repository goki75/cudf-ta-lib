# -*- coding: utf-8 -*-
"""
Overlap Studies - Complex Moving Averages (Pure Python)
These indicators require iterative state or complex logic not supported by cuDF
"""

from typing import Any, Optional
import numpy as np

try:
    from cudf import Series
except ImportError:
    from pandas import Series

from cudf_ta.utils import verify_series, get_offset, to_pandas, to_cudf


def kama(
    close: Series,
    length: Optional[int] = None,
    fast: Optional[int] = None,
    slow: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Kaufman Adaptive Moving Average (Pure Python)

    Uses Efficiency Ratio which requires complex rolling logic
    """
    length = int(length) if length and length > 0 else 10
    fast = int(fast) if fast and fast > 0 else 2
    slow = int(slow) if slow and slow > 0 else 30
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Convert to pandas for complex calculation
    close_pd = to_pandas(close)

    # Calculate Efficiency Ratio
    change = abs(close_pd - close_pd.shift(length))
    volatility = close_pd.diff().abs().rolling(window=length, min_periods=length).sum()
    er = change / volatility.replace(0, np.nan)

    # Smoothing constants
    fast_sc = 2 / (fast + 1)
    slow_sc = 2 / (slow + 1)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2

    # Calculate KAMA iteratively
    kama_values = close_pd.copy()
    for i in range(length, len(kama_values)):
        if not np.isnan(sc.iloc[i]) and not np.isnan(kama_values.iloc[i - 1]):
            kama_values.iloc[i] = kama_values.iloc[i - 1] + sc.iloc[i] * (
                close_pd.iloc[i] - kama_values.iloc[i - 1]
            )
        else:
            kama_values.iloc[i] = np.nan

    # Convert back if needed
    kama_values = to_cudf(kama_values) if isinstance(close, Series) else kama_values

    if offset != 0:
        kama_values = kama_values.shift(offset)
    if "fillna" in kwargs:
        kama_values = kama_values.fillna(kwargs["fillna"])

    kama_values.name = f"KAMA_{length}_{fast}_{slow}"
    kama_values.category = "overlap"
    return kama_values


def linreg(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Linear Regression (Pure Python)

    Uses rolling apply with linear regression
    """
    length = int(length) if length and length > 0 else 14
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    close_pd = to_pandas(close)

    def linear_regression_slope(x):
        """Calculate slope using least squares"""
        if len(x) < 2:
            return np.nan
        x_vals = np.arange(len(x))
        x_mean = x_vals.mean()
        y_mean = x.mean()
        numerator = ((x_vals - x_mean) * (x - y_mean)).sum()
        denominator = ((x_vals - x_mean) ** 2).sum()
        return numerator / denominator if denominator != 0 else 0

    # Calculate slope using rolling apply
    linreg_values = close_pd.rolling(window=length, min_periods=length).apply(
        linear_regression_slope, raw=True
    )

    linreg_values = (
        to_cudf(linreg_values) if isinstance(close, Series) else linreg_values
    )

    if offset != 0:
        linreg_values = linreg_values.shift(offset)
    if "fillna" in kwargs:
        linreg_values = linreg_values.fillna(kwargs["fillna"])

    linreg_values.name = f"LINREG_{length}"
    linreg_values.category = "overlap"
    return linreg_values


def hma(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Hull Moving Average (Pure Python)

    Requires weighted moving average which needs custom weights
    """
    length = int(length) if length and length > 0 else 16
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    close_pd = to_pandas(close)

    # HMA = WMA(2*WMA(n/2) - WMA(n)), sqrt(n)
    half_length = int(length / 2)
    sqrt_length = int(np.sqrt(length))

    # Calculate WMAs with linear weights
    def wma(data, window):
        weights = np.arange(1, window + 1)
        return data.rolling(window=window).apply(
            lambda x: np.dot(x, weights) / weights.sum(), raw=True
        )

    wma_half = wma(close_pd, half_length)
    wma_full = wma(close_pd, length)

    raw_hma = 2 * wma_half - wma_full
    hma_values = wma(raw_hma, sqrt_length)

    hma_values = to_cudf(hma_values) if isinstance(close, Series) else hma_values

    if offset != 0:
        hma_values = hma_values.shift(offset)
    if "fillna" in kwargs:
        hma_values = hma_values.fillna(kwargs["fillna"])

    hma_values.name = f"HMA_{length}"
    hma_values.category = "overlap"
    return hma_values


def midpoint(
    high: Series,
    low: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Midpoint (Pure Python fallback for complex logic)

    Simple implementation: (rolling_max(high) + rolling_min(low)) / 2
    """
    length = int(length) if length and length > 0 else 14
    high = verify_series(high, length)
    low = verify_series(low, length)
    offset = get_offset(offset)

    if high is None or low is None:
        return None

    # Can actually be done with cuDF operations
    max_high = high.rolling(window=length, min_periods=length).max()
    min_low = low.rolling(window=length, min_periods=length).min()
    midpoint_values = (max_high + min_low) / 2

    if offset != 0:
        midpoint_values = midpoint_values.shift(offset)
    if "fillna" in kwargs:
        midpoint_values = midpoint_values.fillna(kwargs["fillna"])

    midpoint_values.name = f"MIDPOINT_{length}"
    midpoint_values.category = "overlap"
    return midpoint_values


def midprice(
    high: Series,
    low: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Midprice (Pure Python fallback)

    Same as midpoint but for close prices
    """
    return midpoint(high, low, length=length, offset=offset, **kwargs)
