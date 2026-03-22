# -*- coding: utf-8 -*-
"""
Momentum Indicators - Advanced (cuDF-compatible)
"""

from typing import Any, Optional
import numpy as np

try:
    from cudf import Series
except ImportError:
    from pandas import Series

from cudf_ta.utils import verify_series, get_offset


def trix(
    close: Series,
    length: Optional[int] = None,
    signal: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """TRIX - Triple EMA rate of change"""
    length = int(length) if length and length > 0 else 18
    signal = int(signal) if signal and signal > 0 else 9
    close = verify_series(close, length + signal)
    offset = get_offset(offset)

    if close is None:
        return None

    # Triple EMA
    ema1 = close.ewm(span=length, adjust=False).mean()
    ema2 = ema1.ewm(span=length, adjust=False).mean()
    ema3 = ema2.ewm(span=length, adjust=False).mean()

    # TRIX is 1-day rate of change of triple EMA
    trix_values = 10000 * ema3.pct_change(1)

    if offset != 0:
        trix_values = trix_values.shift(offset)
    if "fillna" in kwargs:
        trix_values = trix_values.fillna(kwargs["fillna"])

    trix_values.name = f"TRIX_{length}"
    trix_values.category = "momentum"
    return trix_values


def tsi(
    close: Series,
    fast: Optional[int] = None,
    slow: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """True Strength Index - Double smoothed momentum"""
    fast = int(fast) if fast and fast > 0 else 13
    slow = int(slow) if slow and slow > 0 else 25
    close = verify_series(close, slow)
    offset = get_offset(offset)

    if close is None:
        return None

    diff = close.diff()
    abs_diff = diff.abs()

    # Double smooth both
    diff_smooth = (
        diff.ewm(span=slow, adjust=False).mean().ewm(span=fast, adjust=False).mean()
    )
    abs_smooth = (
        abs_diff.ewm(span=slow, adjust=False).mean().ewm(span=fast, adjust=False).mean()
    )

    tsi_values = 100 * diff_smooth / abs_smooth.replace(0, np.nan)

    if offset != 0:
        tsi_values = tsi_values.shift(offset)
    if "fillna" in kwargs:
        tsi_values = tsi_values.fillna(kwargs["fillna"])

    tsi_values.name = f"TSI_{fast}_{slow}"
    tsi_values.category = "momentum"
    return tsi_values


def stochrsi(
    close: Series,
    length: Optional[int] = None,
    rsi_length: Optional[int] = None,
    k: Optional[int] = None,
    d: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Stochastic RSI"""
    length = int(length) if length and length > 0 else 14
    rsi_length = int(rsi_length) if rsi_length and rsi_length > 0 else 14
    k = int(k) if k and k > 0 else 3
    d = int(d) if d and d > 0 else 3

    close = verify_series(close, length + rsi_length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate RSI first
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    avg_gain = gain.ewm(
        alpha=1.0 / rsi_length, min_periods=rsi_length, adjust=False
    ).mean()
    avg_loss = loss.ewm(
        alpha=1.0 / rsi_length, min_periods=rsi_length, adjust=False
    ).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    # Stochastic of RSI
    lowest = rsi.rolling(window=length, min_periods=length).min()
    highest = rsi.rolling(window=length, min_periods=length).max()

    stoch = 100 * (rsi - lowest) / (highest - lowest).replace(0, np.nan)
    stoch_k = stoch.rolling(window=k, min_periods=k).mean()
    stoch_d = stoch_k.rolling(window=d, min_periods=d).mean()

    if offset != 0:
        stoch_k = stoch_k.shift(offset)
        stoch_d = stoch_d.shift(offset)
    if "fillna" in kwargs:
        stoch_k = stoch_k.fillna(kwargs["fillna"])
        stoch_d = stoch_d.fillna(kwargs["fillna"])

    try:
        import cudf

        if isinstance(close, cudf.Series):
            result = cudf.DataFrame(
                {
                    f"STOCHRSIk_{length}_{rsi_length}": stoch_k,
                    f"STOCHRSId_{length}_{rsi_length}": stoch_d,
                }
            )
        else:
            raise ImportError
    except ImportError:
        from pandas import DataFrame

        result = DataFrame(
            {
                f"STOCHRSIk_{length}_{rsi_length}": stoch_k,
                f"STOCHRSId_{length}_{rsi_length}": stoch_d,
            }
        )

    result.category = "momentum"
    return result


def uo(
    high: Series,
    low: Series,
    close: Series,
    fast: Optional[int] = None,
    medium: Optional[int] = None,
    slow: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Ultimate Oscillator"""
    fast = int(fast) if fast and fast > 0 else 7
    medium = int(medium) if medium and medium > 0 else 14
    slow = int(slow) if slow and slow > 0 else 28

    high = verify_series(high, slow)
    low = verify_series(low, slow)
    close = verify_series(close, slow)
    offset = get_offset(offset)

    if any(x is None for x in [high, low, close]):
        return None

    # Buying pressure and true range
    bp = close - np.minimum(low, close.shift(1))
    tr = np.maximum(
        high - low, np.maximum(abs(high - close.shift(1)), abs(low - close.shift(1)))
    )

    # Average for each period
    avg_fast = bp.rolling(fast).sum() / tr.rolling(fast).sum().replace(0, np.nan)
    avg_medium = bp.rolling(medium).sum() / tr.rolling(medium).sum().replace(0, np.nan)
    avg_slow = bp.rolling(slow).sum() / tr.rolling(slow).sum().replace(0, np.nan)

    # Weighted average
    uo_values = 100 * (4 * avg_fast + 2 * avg_medium + avg_slow) / 7

    if offset != 0:
        uo_values = uo_values.shift(offset)
    if "fillna" in kwargs:
        uo_values = uo_values.fillna(kwargs["fillna"])

    uo_values.name = f"UO_{fast}_{medium}_{slow}"
    uo_values.category = "momentum"
    return uo_values


def fisher(
    high: Series,
    low: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Fisher Transform"""
    length = int(length) if length and length > 0 else 9
    high = verify_series(high, length)
    low = verify_series(low, length)
    offset = get_offset(offset)

    if high is None or low is None:
        return None

    # Median price
    median = (high + low) / 2

    # Normalize to -1 to 1
    highest = median.rolling(window=length, min_periods=length).max()
    lowest = median.rolling(window=length, min_periods=length).min()

    value = 2 * ((median - lowest) / (highest - lowest).replace(0, np.nan) - 0.5)
    value = value.clip(-0.999, 0.999)  # Avoid log of negative/zero

    # Fisher transform
    fisher_values = 0.5 * np.log((1 + value) / (1 - value))

    if offset != 0:
        fisher_values = fisher_values.shift(offset)
    if "fillna" in kwargs:
        fisher_values = fisher_values.fillna(kwargs["fillna"])

    fisher_values.name = f"FISHER_{length}"
    fisher_values.category = "momentum"
    return fisher_values
