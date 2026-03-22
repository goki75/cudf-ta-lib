# -*- coding: utf-8 -*-
"""
Core utility functions for cudf-ta-lib
Provides compatibility layer for both cuDF and pandas DataFrames
"""

import logging
from typing import Any, List, Optional, Tuple, Union
import re as re_
from pathlib import Path
from sys import float_info as sflt

import numpy as np

# Try to import cuDF, fall back to pandas
try:
    import cudf
    from cudf import DataFrame, Series

    CUDF_AVAILABLE = True
except ImportError:
    from pandas import DataFrame, Series

    CUDF_AVAILABLE = False

from cudf_ta._meta import Imports

logger = logging.getLogger(__name__)


def _camelCase2Title(x: str) -> str:
    """Convert CamelCase to Title Case."""
    return re_.sub("([a-z])([A-Z])", r"\g<1> \g<2>", x).title()


def get_drift(x: Optional[int]) -> int:
    """Returns an int if not zero, otherwise defaults to one."""
    return int(x) if isinstance(x, int) and x != 0 else 1


def get_offset(x: Optional[int]) -> int:
    """Returns an int, otherwise defaults to zero."""
    return int(x) if isinstance(x, int) else 0


def is_cudf_dataframe(df: Union[DataFrame, Series]) -> bool:
    """Check if the object is a cuDF DataFrame or Series."""
    if not CUDF_AVAILABLE:
        return False
    return isinstance(df, (cudf.DataFrame, cudf.Series))


def is_datetime_ordered(df: Union[DataFrame, Series]) -> bool:
    """Returns True if the index is a datetime and ordered."""
    if is_cudf_dataframe(df):
        # cuDF datetime handling
        try:
            index_is_datetime = df.index.dtype.kind == "M"  # datetime64
            ordered = df.index[0] < df.index[-1]
            return bool(index_is_datetime and ordered)
        except:
            return False
    else:
        # pandas datetime handling
        from pandas.api.types import is_datetime64_any_dtype

        index_is_datetime = is_datetime64_any_dtype(df.index)
        try:
            ordered = df.index[0] < df.index[-1]
        except:
            ordered = False
        return bool(index_is_datetime and ordered)


def is_percent(x: Optional[Union[int, float]]) -> bool:
    """Check if value is a valid percentage (0-100)."""
    if isinstance(x, (int, float)):
        return x is not None and 0 <= x <= 100
    return False


def non_zero_range(high: Series, low: Series) -> Series:
    """
    Returns the difference of two series and adds epsilon to any zero values.
    This occurs commonly in crypto data when 'high' = 'low'.
    """
    diff = high - low

    if is_cudf_dataframe(diff):
        # cuDF approach
        zero_mask = diff == 0
        if zero_mask.any():
            diff = diff + zero_mask * sflt.epsilon
    else:
        # pandas approach
        if diff.eq(0).any():
            diff = diff + sflt.epsilon

    return diff


def signed_series(series: Series, initial: Optional[int] = None) -> Series:
    """
    Returns a Signed Series with or without an initial value.

    Example:
        series = Series([3, 2, 2, 1, 1, 5, 6, 6, 7, 5])
        returns: Series([NaN, -1.0, 0.0, -1.0, 0.0, 1.0, 1.0, 0.0, 1.0, -1.0])
    """
    series = verify_series(series)

    if is_cudf_dataframe(series):
        # cuDF approach
        sign = series.diff(1)
        sign = sign.fillna(0)

        # Create conditions
        positive = sign > 0
        negative = sign < 0

        # Apply signs using where
        sign = sign.where(~positive, 1)
        sign = sign.where(~negative, -1)

        if initial is not None:
            # Note: cuDF doesn't support .iloc[0] assignment directly
            # We'd need to convert to pandas for this, or use a different approach
            pass
    else:
        # pandas approach
        sign = series.diff(1)
        sign[sign > 0] = 1
        sign[sign < 0] = -1
        sign.iloc[0] = initial

    return sign


def unsigned_differences(
    series: Series, amount: Optional[int] = None, **kwargs: Any
) -> Tuple[Series, Series]:
    """
    Unsigned Differences
    Returns two Series, an unsigned positive and unsigned negative series.
    """
    amount = int(amount) if amount is not None else 1

    if is_cudf_dataframe(series):
        negative = series.diff(amount)
        negative = negative.fillna(0)
        positive = negative.copy()

        # Apply masks
        positive = (positive > 0).astype(type(positive.dtype))
        negative = (negative < 0).astype(type(negative.dtype))

        if kwargs.pop("asint", False):
            positive = positive.astype(int)
            negative = negative.astype(int)
    else:
        negative = series.diff(amount)
        negative.fillna(0, inplace=True)
        positive = negative.copy()

        positive[positive <= 0] = 0
        positive[positive > 0] = 1

        negative[negative >= 0] = 0
        negative[negative < 0] = 1

        if kwargs.pop("asint", False):
            positive = positive.astype(int)
            negative = negative.astype(int)

    return positive, negative


def verify_series(
    series: Optional[Series], min_length: Optional[Union[int, float]] = None
) -> Optional[Series]:
    """
    Verify that a Series is valid and meets minimum length requirements.
    """
    if series is None:
        return None

    has_length = min_length is not None and isinstance(min_length, (int, float))

    # Check if it's a valid Series type (pandas or cuDF)
    try:
        import pandas as pd

        is_valid_series = isinstance(series, pd.Series)
    except ImportError:
        is_valid_series = False

    if CUDF_AVAILABLE:
        is_valid_series = is_valid_series or isinstance(series, cudf.Series)

    if is_valid_series:
        if has_length and len(series) < min_length:
            logger.warning(
                f"[X] Series has {len(series)} rows but indicator requires"
                f" at least {min_length}. Returning None."
            )
            return None
        return series

    return None


def to_cudf(df: Union[DataFrame, Series]) -> Union[DataFrame, Series]:
    """Convert pandas DataFrame/Series to cuDF if available."""
    if CUDF_AVAILABLE and not is_cudf_dataframe(df):
        if isinstance(df, (np.ndarray, list)):
            # Convert array/list to cuDF
            return cudf.Series(df)
        return cudf.from_pandas(df)
    return df


def to_pandas(df: Union[DataFrame, Series]) -> Union[DataFrame, Series]:
    """Convert cuDF DataFrame/Series to pandas."""
    if CUDF_AVAILABLE and is_cudf_dataframe(df):
        return df.to_pandas()
    return df


def get_ma_type(name: str) -> str:
    """
    Helper function that returns the moving average type identifier.
    Replaces tal_ma from original library (no TA-Lib dependency).
    """
    if isinstance(name, str) and len(name) > 1:
        name = name.lower()
        valid_types = ["sma", "ema", "wma", "dema", "tema", "trima", "kama", "t3"]
        if name in valid_types:
            return name
    return "sma"  # Default


def rolling_mean(
    series: Series, window: int, min_periods: Optional[int] = None
) -> Series:
    """Compute rolling mean with cuDF or pandas fallback."""
    min_periods = min_periods or window
    return series.rolling(window=window, min_periods=min_periods).mean()


def rolling_std(
    series: Series, window: int, min_periods: Optional[int] = None
) -> Series:
    """Compute rolling standard deviation."""
    min_periods = min_periods or window
    return series.rolling(window=window, min_periods=min_periods).std()


def rolling_min(
    series: Series, window: int, min_periods: Optional[int] = None
) -> Series:
    """Compute rolling minimum."""
    min_periods = min_periods or window
    return series.rolling(window=window, min_periods=min_periods).min()


def rolling_max(
    series: Series, window: int, min_periods: Optional[int] = None
) -> Series:
    """Compute rolling maximum."""
    min_periods = min_periods or window
    return series.rolling(window=window, min_periods=min_periods).max()


def rolling_sum(
    series: Series, window: int, min_periods: Optional[int] = None
) -> Series:
    """Compute rolling sum."""
    min_periods = min_periods or window
    return series.rolling(window=window, min_periods=min_periods).sum()


def ema(series: Series, span: int, adjust: bool = False) -> Series:
    """Compute exponential moving average."""
    return series.ewm(span=span, adjust=adjust).mean()


def shift(
    series: Series, periods: int = 1, fill_value: Optional[float] = None
) -> Series:
    """Shift series with optional fill value."""
    if fill_value is not None and is_cudf_dataframe(series):
        # cuDF doesn't support fill_value in shift directly in older versions
        result = series.shift(periods)
        if periods > 0:
            result = result.fillna(fill_value)
        return result
    elif fill_value is not None:
        return series.shift(periods, fill_value=fill_value)
    return series.shift(periods)
