# -*- coding: utf-8 -*-
"""
Momentum Indicators - Basic Oscillators (cuDF-compatible)
"""

from typing import Any, Optional
import numpy as np

try:
    from cudf import Series
except ImportError:
    from pandas import Series

from cudf_ta.utils import verify_series, get_offset


def ao(
    high: Series,
    low: Series,
    fast: Optional[int] = None,
    slow: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Awesome Oscillator: SMA(median_price, fast) - SMA(median_price, slow)"""
    fast = int(fast) if fast and fast > 0 else 5
    slow = int(slow) if slow and slow > 0 else 34

    high = verify_series(high, slow)
    low = verify_series(low, slow)
    offset = get_offset(offset)

    if high is None or low is None:
        return None

    median_price = (high + low) / 2
    ao_values = (
        median_price.rolling(window=fast, min_periods=fast).mean()
        - median_price.rolling(window=slow, min_periods=slow).mean()
    )

    if offset != 0:
        ao_values = ao_values.shift(offset)
    if "fillna" in kwargs:
        ao_values = ao_values.fillna(kwargs["fillna"])

    ao_values.name = f"AO_{fast}_{slow}"
    ao_values.category = "momentum"
    return ao_values


def apo(
    close: Series,
    fast: Optional[int] = None,
    slow: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Absolute Price Oscillator: EMA(close, fast) - EMA(close, slow)"""
    fast = int(fast) if fast and fast > 0 else 12
    slow = int(slow) if slow and slow > 0 else 26

    if fast > slow:
        fast, slow = slow, fast

    close = verify_series(close, slow)
    offset = get_offset(offset)

    if close is None:
        return None

    apo_values = (
        close.ewm(span=fast, adjust=False).mean()
        - close.ewm(span=slow, adjust=False).mean()
    )

    if offset != 0:
        apo_values = apo_values.shift(offset)
    if "fillna" in kwargs:
        apo_values = apo_values.fillna(kwargs["fillna"])

    apo_values.name = f"APO_{fast}_{slow}"
    apo_values.category = "momentum"
    return apo_values


def bias(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Bias: (close / SMA(close)) - 1"""
    length = int(length) if length and length > 0 else 26
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    sma = close.rolling(window=length, min_periods=length).mean()
    bias_values = (close / sma) - 1

    if offset != 0:
        bias_values = bias_values.shift(offset)
    if "fillna" in kwargs:
        bias_values = bias_values.fillna(kwargs["fillna"])

    bias_values.name = f"BIAS_{length}"
    bias_values.category = "momentum"
    return bias_values


def bop(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Balance of Power: (close - open) / (high - low)"""
    open_ = verify_series(open_, 1)
    high = verify_series(high, 1)
    low = verify_series(low, 1)
    close = verify_series(close, 1)
    offset = get_offset(offset)

    if any(x is None for x in [open_, high, low, close]):
        return None

    diff = high - low
    diff = diff.replace(0, np.nan)  # Avoid division by zero
    bop_values = (close - open_) / diff

    if offset != 0:
        bop_values = bop_values.shift(offset)
    if "fillna" in kwargs:
        bop_values = bop_values.fillna(kwargs["fillna"])

    bop_values.name = "BOP"
    bop_values.category = "momentum"
    return bop_values


def cmo(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Chande Momentum Oscillator"""
    length = int(length) if length and length > 0 else 14
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    diff = close.diff()
    pos_sum = diff.clip(lower=0).rolling(window=length, min_periods=length).sum()
    neg_sum = (-diff).clip(lower=0).rolling(window=length, min_periods=length).sum()

    cmo_values = 100 * (pos_sum - neg_sum) / (pos_sum + neg_sum).replace(0, np.nan)

    if offset != 0:
        cmo_values = cmo_values.shift(offset)
    if "fillna" in kwargs:
        cmo_values = cmo_values.fillna(kwargs["fillna"])

    cmo_values.name = f"CMO_{length}"
    cmo_values.category = "momentum"
    return cmo_values


def roc(
    close: Series,
    length: Optional[int] = None,
    scalar: Optional[float] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Rate of Change: scalar * (close - close.shift(length)) / close.shift(length)"""
    length = int(length) if length and length > 0 else 10
    scalar = float(scalar) if scalar else 100
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    prev_close = close.shift(length)
    roc_values = scalar * (close - prev_close) / prev_close.replace(0, np.nan)

    if offset != 0:
        roc_values = roc_values.shift(offset)
    if "fillna" in kwargs:
        roc_values = roc_values.fillna(kwargs["fillna"])

    roc_values.name = f"ROC_{length}"
    roc_values.category = "momentum"
    return roc_values


def mom(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Momentum: close.diff(length)"""
    length = int(length) if length and length > 0 else 10
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    mom_values = close.diff(length)

    if offset != 0:
        mom_values = mom_values.shift(offset)
    if "fillna" in kwargs:
        mom_values = mom_values.fillna(kwargs["fillna"])

    mom_values.name = f"MOM_{length}"
    mom_values.category = "momentum"
    return mom_values


def ppo(
    close: Series,
    fast: Optional[int] = None,
    slow: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Percentage Price Oscillator"""
    fast = int(fast) if fast and fast > 0 else 12
    slow = int(slow) if slow and slow > 0 else 26

    if fast > slow:
        fast, slow = slow, fast

    close = verify_series(close, slow)
    offset = get_offset(offset)

    if close is None:
        return None

    fast_ma = close.ewm(span=fast, adjust=False).mean()
    slow_ma = close.ewm(span=slow, adjust=False).mean()
    ppo_values = 100 * (fast_ma - slow_ma) / slow_ma.replace(0, np.nan)

    if offset != 0:
        ppo_values = ppo_values.shift(offset)
    if "fillna" in kwargs:
        ppo_values = ppo_values.fillna(kwargs["fillna"])

    ppo_values.name = f"PPO_{fast}_{slow}"
    ppo_values.category = "momentum"
    return ppo_values
