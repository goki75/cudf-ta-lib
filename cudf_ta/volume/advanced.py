# -*- coding: utf-8 -*-
"""
Volume Indicators - Advanced (cuDF-compatible)
"""

from typing import Any, Optional
import numpy as np

try:
    from cudf import Series
except ImportError:
    from pandas import Series

from cudf_ta.utils import verify_series, get_offset


def eom(
    high: Series,
    low: Series,
    close: Series,
    volume: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Ease of Movement"""
    length = int(length) if length and length > 0 else 14
    high = verify_series(high, length)
    low = verify_series(low, length)
    close = verify_series(close, length)
    volume = verify_series(volume, length)
    offset = get_offset(offset)

    if any(x is None for x in [high, low, close, volume]):
        return None

    # Distance moved
    distance = ((high + low) / 2) - ((high.shift(1) + low.shift(1)) / 2)
    # Box ratio
    box_ratio = (volume / 1000000) / (high - low)
    box_ratio = box_ratio.replace(0, np.nan)

    eom_values = distance / box_ratio
    eom_values = eom_values.rolling(window=length, min_periods=length).mean()

    if offset != 0:
        eom_values = eom_values.shift(offset)
    if "fillna" in kwargs:
        eom_values = eom_values.fillna(kwargs["fillna"])

    eom_values.name = f"EOM_{length}"
    eom_values.category = "volume"
    return eom_values


def kvo(
    high: Series,
    low: Series,
    close: Series,
    volume: Series,
    fast: Optional[int] = None,
    slow: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Klinger Volume Oscillator"""
    fast = int(fast) if fast and fast > 0 else 34
    slow = int(slow) if slow and slow > 0 else 55

    if fast > slow:
        fast, slow = slow, fast

    high = verify_series(high, slow)
    low = verify_series(low, slow)
    close = verify_series(close, slow)
    volume = verify_series(volume, slow)
    offset = get_offset(offset)

    if any(x is None for x in [high, low, close, volume]):
        return None

    # Trend
    trend = np.where(close > close.shift(1), 1, -1)
    trend = Series(trend, index=close.index)

    # DM
    dm = high - low

    # CM
    cm = (volume * trend * abs(2 * dm / (high + low) - 1)).cumsum()

    # KVO
    kvo_values = (
        cm.ewm(span=fast, adjust=False).mean() - cm.ewm(span=slow, adjust=False).mean()
    )

    if offset != 0:
        kvo_values = kvo_values.shift(offset)
    if "fillna" in kwargs:
        kvo_values = kvo_values.fillna(kwargs["fillna"])

    kvo_values.name = f"KVO_{fast}_{slow}"
    kvo_values.category = "volume"
    return kvo_values


def efi(
    close: Series,
    volume: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Elder's Force Index"""
    length = int(length) if length and length > 0 else 13
    close = verify_series(close, length)
    volume = verify_series(volume, length)
    offset = get_offset(offset)

    if close is None or volume is None:
        return None

    force = (close - close.shift(1)) * volume
    efi_values = force.ewm(span=length, adjust=False).mean()

    if offset != 0:
        efi_values = efi_values.shift(offset)
    if "fillna" in kwargs:
        efi_values = efi_values.fillna(kwargs["fillna"])

    efi_values.name = f"EFI_{length}"
    efi_values.category = "volume"
    return efi_values


def pvt(
    close: Series, volume: Series, offset: Optional[int] = None, **kwargs: Any
) -> Optional[Series]:
    """Price Volume Trend"""
    close = verify_series(close, 2)
    volume = verify_series(volume, 2)
    offset = get_offset(offset)

    if close is None or volume is None:
        return None

    # PVT = previous PVT + volume × (close - previous close) / previous close
    pct_change = close.pct_change()
    pvt_values = (volume * pct_change).cumsum()

    if offset != 0:
        pvt_values = pvt_values.shift(offset)
    if "fillna" in kwargs:
        pvt_values = pvt_values.fillna(kwargs["fillna"])

    pvt_values.name = "PVT"
    pvt_values.category = "volume"
    return pvt_values


def vfi(
    close: Series,
    volume: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Volume Flow Indicator"""
    length = int(length) if length and length > 0 else 130
    close = verify_series(close, length)
    volume = verify_series(volume, length)
    offset = get_offset(offset)

    if close is None or volume is None:
        return None

    # Typical price
    tp = close
    tp_change = tp - tp.shift(1)

    # Cutoff
    cutoff = tp.rolling(window=length, min_periods=length).std() * 0.2

    # Money flow
    mf = np.where(tp_change > cutoff, volume, np.where(tp_change < -cutoff, -volume, 0))
    mf = Series(mf, index=close.index)

    # Volume Flow
    vf = mf.rolling(window=length, min_periods=length).sum()
    vfi_values = vf.ewm(span=length, adjust=False).mean()

    if offset != 0:
        vfi_values = vfi_values.shift(offset)
    if "fillna" in kwargs:
        vfi_values = vfi_values.fillna(kwargs["fillna"])

    vfi_values.name = f"VFI_{length}"
    vfi_values.category = "volume"
    return vfi_values


def nvi(
    close: Series,
    volume: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Negative Volume Index"""
    length = int(length) if length and length > 0 else 255
    close = verify_series(close, length)
    volume = verify_series(volume, length)
    offset = get_offset(offset)

    if close is None or volume is None:
        return None

    # ROC when volume decreases
    roc = close.pct_change()
    nvi_change = np.where(volume < volume.shift(1), roc, 0)
    nvi_change = Series(nvi_change, index=close.index)

    # Cumulative NVI
    nvi_values = 1000 + nvi_change.cumsum() * 1000

    if offset != 0:
        nvi_values = nvi_values.shift(offset)
    if "fillna" in kwargs:
        nvi_values = nvi_values.fillna(kwargs["fillna"])

    nvi_values.name = f"NVI_{length}"
    nvi_values.category = "volume"
    return nvi_values


def pvi(
    close: Series,
    volume: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Positive Volume Index"""
    length = int(length) if length and length > 0 else 255
    close = verify_series(close, length)
    volume = verify_series(volume, length)
    offset = get_offset(offset)

    if close is None or volume is None:
        return None

    # ROC when volume increases
    roc = close.pct_change()
    pvi_change = np.where(volume > volume.shift(1), roc, 0)
    pvi_change = Series(pvi_change, index=close.index)

    # Cumulative PVI
    pvi_values = 1000 + pvi_change.cumsum() * 1000

    if offset != 0:
        pvi_values = pvi_values.shift(offset)
    if "fillna" in kwargs:
        pvi_values = pvi_values.fillna(kwargs["fillna"])

    pvi_values.name = f"PVI_{length}"
    pvi_values.category = "volume"
    return pvi_values
