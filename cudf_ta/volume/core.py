# -*- coding: utf-8 -*-
"""
Volume Indicators - GPU-accelerated via cuDF
"""

from typing import Any, Optional
import numpy as np

try:
    from cudf import Series
    from cudf import DataFrame
except ImportError:
    from pandas import Series, DataFrame

from cudf_ta.utils import verify_series, get_offset


def obv(
    close: Series, volume: Series, offset: Optional[int] = None, **kwargs: Any
) -> Optional[Series]:
    """
    On Balance Volume (OBV)

    Calculation:
        If close > close.shift(1): obv += volume
        If close < close.shift(1): obv -= volume

    Args:
        close: Series of 'close' prices
        volume: Series of 'volume' values
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with OBV values
    """
    close = verify_series(close, 2)
    volume = verify_series(volume, 2)
    offset = get_offset(offset)

    if close is None or volume is None:
        return None

    # Calculate price changes
    price_change = close.diff()

    # Create signed volume
    signed_volume = volume.copy()
    signed_volume = signed_volume.where(price_change >= 0, -signed_volume)
    signed_volume = signed_volume.where(price_change != 0, 0)

    # Calculate cumulative OBV
    obv_values = signed_volume.cumsum()

    # Apply offset
    if offset != 0:
        obv_values = obv_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        obv_values = obv_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            obv_values = obv_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            obv_values = obv_values.bfill()

    obv_values.name = "OBV"
    obv_values.category = "volume"

    return obv_values


def ad(
    high: Series,
    low: Series,
    close: Series,
    volume: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Accumulation/Distribution Line (ADL)

    Calculation:
        mfm = ((close - low) - (high - close)) / (high - low)
        mfv = mfm * volume
        ad = mfv.cumsum()

    Args:
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Series of 'close' prices
        volume: Series of 'volume' values
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with AD values
    """
    high = verify_series(high, 2)
    low = verify_series(low, 2)
    close = verify_series(close, 2)
    volume = verify_series(volume, 2)
    offset = get_offset(offset)

    if high is None or low is None or close is None or volume is None:
        return None

    # Avoid division by zero
    diff = high - low
    diff = diff.replace(0, np.nan)

    # Calculate Money Flow Multiplier
    mfm = ((close - low) - (high - close)) / diff

    # Calculate Money Flow Volume
    mfv = mfm * volume

    # Calculate Accumulation/Distribution Line
    ad_values = mfv.cumsum()

    # Apply offset
    if offset != 0:
        ad_values = ad_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        ad_values = ad_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            ad_values = ad_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            ad_values = ad_values.bfill()

    ad_values.name = "AD"
    ad_values.category = "volume"

    return ad_values


def adosc(
    high: Series,
    low: Series,
    close: Series,
    volume: Series,
    fast: Optional[int] = None,
    slow: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Accumulation/Distribution Oscillator

    Calculation:
        adl = AD(high, low, close, volume)
        adosc = EMA(adl, fast) - EMA(adl, slow)

    Args:
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Series of 'close' prices
        volume: Series of 'volume' values
        fast: Fast EMA period. Default: 3
        slow: Slow EMA period. Default: 10
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with ADOSC values
    """
    fast = int(fast) if fast and fast > 0 else 3
    slow = int(slow) if slow and slow > 0 else 10

    if fast > slow:
        fast, slow = slow, fast

    high = verify_series(high, slow)
    low = verify_series(low, slow)
    close = verify_series(close, slow)
    volume = verify_series(volume, slow)
    offset = get_offset(offset)

    if high is None or low is None or close is None or volume is None:
        return None

    # Calculate ADL first
    diff = high - low
    diff = diff.replace(0, np.nan)
    mfm = ((close - low) - (high - close)) / diff
    mfv = mfm * volume
    adl = mfv.cumsum()

    # Calculate oscillator
    fast_ema = adl.ewm(span=fast, adjust=False).mean()
    slow_ema = adl.ewm(span=slow, adjust=False).mean()
    adosc_values = fast_ema - slow_ema

    # Apply offset
    if offset != 0:
        adosc_values = adosc_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        adosc_values = adosc_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            adosc_values = adosc_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            adosc_values = adosc_values.bfill()

    adosc_values.name = f"ADOSC_{fast}_{slow}"
    adosc_values.category = "volume"

    return adosc_values


def cmf(
    high: Series,
    low: Series,
    close: Series,
    volume: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Chaikin Money Flow (CMF)

    Calculation:
        mfm = ((close - low) - (high - close)) / (high - low)
        mfv = mfm * volume
        cmf = mfv.rolling(length).sum() / volume.rolling(length).sum()

    Args:
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Series of 'close' prices
        volume: Series of 'volume' values
        length: Period. Default: 20
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with CMF values
    """
    length = int(length) if length and length > 0 else 20

    high = verify_series(high, length)
    low = verify_series(low, length)
    close = verify_series(close, length)
    volume = verify_series(volume, length)
    offset = get_offset(offset)

    if high is None or low is None or close is None or volume is None:
        return None

    # Calculate Money Flow Multiplier
    diff = high - low
    diff = diff.replace(0, np.nan)
    mfm = ((close - low) - (high - close)) / diff

    # Calculate Money Flow Volume
    mfv = mfm * volume

    # Calculate CMF
    cmf_values = (
        mfv.rolling(window=length, min_periods=length).sum()
        / volume.rolling(window=length, min_periods=length).sum()
    )

    # Apply offset
    if offset != 0:
        cmf_values = cmf_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        cmf_values = cmf_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            cmf_values = cmf_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            cmf_values = cmf_values.bfill()

    cmf_values.name = f"CMF_{length}"
    cmf_values.category = "volume"

    return cmf_values


def mfi(
    high: Series,
    low: Series,
    close: Series,
    volume: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Money Flow Index (MFI)

    Calculation:
        tp = (high + low + close) / 3
        mf = tp * volume

        positive_flow = mf.where(tp > tp.shift(1), 0).rolling(length).sum()
        negative_flow = mf.where(tp < tp.shift(1), 0).rolling(length).sum()

        mfi = 100 - (100 / (1 + positive_flow / negative_flow))

    Args:
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Series of 'close' prices
        volume: Series of 'volume' values
        length: Period. Default: 14
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with MFI values (0-100)
    """
    length = int(length) if length and length > 0 else 14

    high = verify_series(high, length)
    low = verify_series(low, length)
    close = verify_series(close, length)
    volume = verify_series(volume, length)
    offset = get_offset(offset)

    if high is None or low is None or close is None or volume is None:
        return None

    # Calculate typical price and money flow
    tp = (high + low + close) / 3
    mf = tp * volume

    # Calculate positive and negative money flow
    tp_change = tp.diff()
    positive_mf = mf.where(tp_change > 0, 0)
    negative_mf = mf.where(tp_change < 0, 0)

    # Sum over the period
    positive_sum = positive_mf.rolling(window=length, min_periods=length).sum()
    negative_sum = negative_mf.rolling(window=length, min_periods=length).sum()

    # Calculate MFI
    ratio = positive_sum / negative_sum.replace(0, np.nan)
    mfi_values = 100 - (100 / (1 + ratio))

    # Apply offset
    if offset != 0:
        mfi_values = mfi_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        mfi_values = mfi_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            mfi_values = mfi_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            mfi_values = mfi_values.bfill()

    mfi_values.name = f"MFI_{length}"
    mfi_values.category = "volume"

    return mfi_values
