# -*- coding: utf-8 -*-
"""
Volatility Indicators - Advanced (cuDF-compatible)
"""

from typing import Any, Optional
import numpy as np

try:
    from cudf import Series, DataFrame
except ImportError:
    from pandas import Series, DataFrame

from cudf_ta.utils import verify_series, get_offset


def true_range(
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """True Range: max(high-low, |high-close_prev|, |low-close_prev|)"""
    high = verify_series(high, 2)
    low = verify_series(low, 2)
    close = verify_series(close, 2)
    offset = get_offset(offset)

    if any(x is None for x in [high, low, close]):
        return None

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()

    tr_values = np.maximum(np.maximum(tr1, tr2), tr3)

    if offset != 0:
        tr_values = tr_values.shift(offset)
    if "fillna" in kwargs:
        tr_values = tr_values.fillna(kwargs["fillna"])

    tr_values.name = "TRUERANGE"
    tr_values.category = "volatility"
    return tr_values


def donchian(
    high: Series,
    low: Series,
    close: Optional[Series] = None,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[DataFrame]:
    """Donchian Channels"""
    length = int(length) if length and length > 0 else 20
    high = verify_series(high, length)
    low = verify_series(low, length)

    if any(x is None for x in [high, low]):
        return None

    offset = get_offset(offset)

    upper = high.rolling(window=length, min_periods=length).max()
    lower = low.rolling(window=length, min_periods=length).min()
    middle = (upper + lower) / 2

    if offset != 0:
        upper = upper.shift(offset)
        middle = middle.shift(offset)
        lower = lower.shift(offset)
    if "fillna" in kwargs:
        upper = upper.fillna(kwargs["fillna"])
        middle = middle.fillna(kwargs["fillna"])
        lower = lower.fillna(kwargs["fillna"])

    result = DataFrame(
        {
            f"DCU_{length}": upper,
            f"DCM_{length}": middle,
            f"DCL_{length}": lower,
        }
    )
    result.category = "volatility"
    return result


def aberration(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[DataFrame]:
    """Keltner Aberration - Simple deviation from MA"""
    length = int(length) if length and length > 0 else 20
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    ma = close.rolling(window=length, min_periods=length).mean()
    std = close.rolling(window=length, min_periods=length).std()

    upper = ma + 2 * std
    lower = ma - 2 * std

    if offset != 0:
        upper = upper.shift(offset)
        ma = ma.shift(offset)
        lower = lower.shift(offset)
    if "fillna" in kwargs:
        upper = upper.fillna(kwargs["fillna"])
        ma = ma.fillna(kwargs["fillna"])
        lower = lower.fillna(kwargs["fillna"])

    result = DataFrame(
        {
            f"ABU_{length}": upper,
            f"ABM_{length}": ma,
            f"ABL_{length}": lower,
        }
    )
    result.category = "volatility"
    return result


def accbands(
    high: Series,
    low: Series,
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[DataFrame]:
    """Acceleration Bands"""
    length = int(length) if length and length > 0 else 20
    high = verify_series(high, length)
    low = verify_series(low, length)
    close = verify_series(close, length)
    offset = get_offset(offset)

    if any(x is None for x in [high, low, close]):
        return None

    # Average price
    avg_price = (high + low) / 2

    # Bands based on volatility (high-low)
    volatility = (high - low).rolling(window=length, min_periods=length).mean()
    middle = close.rolling(window=length, min_periods=length).mean()

    upper = middle + 4 * volatility
    lower = middle - 4 * volatility

    if offset != 0:
        upper = upper.shift(offset)
        middle = middle.shift(offset)
        lower = lower.shift(offset)
    if "fillna" in kwargs:
        upper = upper.fillna(kwargs["fillna"])
        middle = middle.fillna(kwargs["fillna"])
        lower = lower.fillna(kwargs["fillna"])

    result = DataFrame(
        {
            f"ACCU_{length}": upper,
            f"ACCM_{length}": middle,
            f"ACCL_{length}": lower,
        }
    )
    result.category = "volatility"
    return result


def massi(
    high: Series,
    low: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Mass Index"""
    length = int(length) if length and length > 0 else 10
    high = verify_series(high, length)
    low = verify_series(low, length)
    offset = get_offset(offset)

    if high is None or low is None:
        return None

    # Single EMA of range
    ema_range = (high - low).ewm(span=length, adjust=False).mean()
    # Double EMA of range
    double_ema = ema_range.ewm(span=length, adjust=False).mean()

    # Mass index
    mass_values = (
        (ema_range / double_ema.replace(0, np.nan))
        .rolling(window=length, min_periods=length)
        .sum()
    )

    if offset != 0:
        mass_values = mass_values.shift(offset)
    if "fillna" in kwargs:
        mass_values = mass_values.fillna(kwargs["fillna"])

    mass_values.name = f"MASSI_{length}"
    mass_values.category = "volatility"
    return mass_values


def rvi(
    close: Series,
    high: Optional[Series] = None,
    low: Optional[Series] = None,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Relative Volatility Index"""
    length = int(length) if length and length > 0 else 14
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Use high/low if provided, otherwise use close
    if high is not None and low is not None:
        high = verify_series(high, length)
        low = verify_series(low, length)
        if high is None or low is None:
            return None
        std_up = high.rolling(window=length, min_periods=length).std()
        std_down = low.rolling(window=length, min_periods=length).std()
    else:
        diff = close.diff()
        std_up = diff.clip(lower=0).rolling(window=length, min_periods=length).std()
        std_down = (
            (-diff).clip(lower=0).rolling(window=length, min_periods=length).std()
        )

    rvi_values = 100 * std_up / (std_up + std_down).replace(0, np.nan)

    if offset != 0:
        rvi_values = rvi_values.shift(offset)
    if "fillna" in kwargs:
        rvi_values = rvi_values.fillna(kwargs["fillna"])

    rvi_values.name = f"RVI_{length}"
    rvi_values.category = "volatility"
    return rvi_values
