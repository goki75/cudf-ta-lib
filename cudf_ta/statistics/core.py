# -*- coding: utf-8 -*-
"""
Statistics Indicators - GPU-accelerated via cuDF
"""

from typing import Any, Optional
import numpy as np

try:
    from cudf import Series
except ImportError:
    from pandas import Series

from cudf_ta.utils import verify_series, get_offset


def stdev(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Standard Deviation

    Calculation:
        stdev = close.rolling(length).std()

    Args:
        close: Series of 'close' prices
        length: Period. Default: 30
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with standard deviation values
    """
    length = int(length) if length and length > 0 else 30
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate standard deviation
    stdev_values = close.rolling(window=length, min_periods=length).std()

    # Apply offset
    if offset != 0:
        stdev_values = stdev_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        stdev_values = stdev_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            stdev_values = stdev_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            stdev_values = stdev_values.bfill()

    stdev_values.name = f"STDEV_{length}"
    stdev_values.category = "statistics"

    return stdev_values


def variance(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Variance

    Calculation:
        variance = close.rolling(length).var()

    Args:
        close: Series of 'close' prices
        length: Period. Default: 30
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with variance values
    """
    length = int(length) if length and length > 0 else 30
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate variance
    var_values = close.rolling(window=length, min_periods=length).var()

    # Apply offset
    if offset != 0:
        var_values = var_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        var_values = var_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            var_values = var_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            var_values = var_values.bfill()

    var_values.name = f"VAR_{length}"
    var_values.category = "statistics"

    return var_values


def zscore(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Z-Score

    Calculation:
        mean = close.rolling(length).mean()
        stdev = close.rolling(length).std()
        zscore = (close - mean) / stdev

    Args:
        close: Series of 'close' prices
        length: Period. Default: 30
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with Z-score values
    """
    length = int(length) if length and length > 0 else 30
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate rolling statistics
    mean = close.rolling(window=length, min_periods=length).mean()
    std = close.rolling(window=length, min_periods=length).std()

    # Calculate Z-score
    zscore_values = (close - mean) / std.replace(0, np.nan)

    # Apply offset
    if offset != 0:
        zscore_values = zscore_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        zscore_values = zscore_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            zscore_values = zscore_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            zscore_values = zscore_values.bfill()

    zscore_values.name = f"Z_{length}"
    zscore_values.category = "statistics"

    return zscore_values


def skew(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Skewness

    Calculation:
        skew = close.rolling(length).skew()

    Args:
        close: Series of 'close' prices
        length: Period. Default: 30
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with skewness values
    """
    length = int(length) if length and length > 0 else 30
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate skewness
    skew_values = close.rolling(window=length, min_periods=length).skew()

    # Apply offset
    if offset != 0:
        skew_values = skew_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        skew_values = skew_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            skew_values = skew_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            skew_values = skew_values.bfill()

    skew_values.name = f"SKEW_{length}"
    skew_values.category = "statistics"

    return skew_values


def kurtosis(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Kurtosis

    Calculation:
        kurtosis = close.rolling(length).kurt()

    Args:
        close: Series of 'close' prices
        length: Period. Default: 30
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with kurtosis values
    """
    length = int(length) if length and length > 0 else 30
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate kurtosis
    kurt_values = close.rolling(window=length, min_periods=length).kurt()

    # Apply offset
    if offset != 0:
        kurt_values = kurt_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        kurt_values = kurt_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            kurt_values = kurt_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            kurt_values = kurt_values.bfill()

    kurt_values.name = f"KURT_{length}"
    kurt_values.category = "statistics"

    return kurt_values
