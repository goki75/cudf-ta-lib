# -*- coding: utf-8 -*-
"""
Overlap Studies - Additional Moving Averages (cuDF-compatible)
"""

from typing import Any, Optional
import numpy as np

try:
    from cudf import Series
except ImportError:
    from pandas import Series

from cudf_ta.utils import verify_series, get_offset


def trima(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Triangular Moving Average: Double smoothed SMA"""
    length = int(length) if length and length > 0 else 10
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    n1 = int(np.ceil(length / 2))
    n2 = int(np.floor(length / 2) + 1)

    sma1 = close.rolling(window=n1, min_periods=n1).mean()
    trima_values = sma1.rolling(window=n2, min_periods=n2).mean()

    if offset != 0:
        trima_values = trima_values.shift(offset)
    if "fillna" in kwargs:
        trima_values = trima_values.fillna(kwargs["fillna"])

    trima_values.name = f"TRIMA_{length}"
    trima_values.category = "overlap"
    return trima_values


def rma(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Wilder's Moving Average (RMA): EWM with alpha=1/length"""
    length = int(length) if length and length > 0 else 10
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    rma_values = close.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()

    if offset != 0:
        rma_values = rma_values.shift(offset)
    if "fillna" in kwargs:
        rma_values = rma_values.fillna(kwargs["fillna"])

    rma_values.name = f"RMA_{length}"
    rma_values.category = "overlap"
    return rma_values


def vwma(
    close: Series,
    volume: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Volume Weighted Moving Average"""
    length = int(length) if length and length > 0 else 10
    close = verify_series(close, length)
    volume = verify_series(volume, length)
    offset = get_offset(offset)

    if close is None or volume is None:
        return None

    vwma_values = (close * volume).rolling(
        window=length, min_periods=length
    ).sum() / volume.rolling(window=length, min_periods=length).sum()

    if offset != 0:
        vwma_values = vwma_values.shift(offset)
    if "fillna" in kwargs:
        vwma_values = vwma_values.fillna(kwargs["fillna"])

    vwma_values.name = f"VWMA_{length}"
    vwma_values.category = "overlap"
    return vwma_values


def t3(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """T3 Moving Average: Triple EMA with volume factor"""
    length = int(length) if length and length > 0 else 10
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # T3 is essentially a triple EMA
    ema1 = close.ewm(span=length, adjust=False).mean()
    ema2 = ema1.ewm(span=length, adjust=False).mean()
    ema3 = ema2.ewm(span=length, adjust=False).mean()
    ema4 = ema3.ewm(span=length, adjust=False).mean()
    ema5 = ema4.ewm(span=length, adjust=False).mean()
    ema6 = ema5.ewm(span=length, adjust=False).mean()

    # T3 formula
    t3_values = 3 * (ema2 - ema4) + ema6

    if offset != 0:
        t3_values = t3_values.shift(offset)
    if "fillna" in kwargs:
        t3_values = t3_values.fillna(kwargs["fillna"])

    t3_values.name = f"T3_{length}"
    t3_values.category = "overlap"
    return t3_values


def zlma(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Zero Lag Moving Average"""
    length = int(length) if length and length > 0 else 10
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    ema = close.ewm(span=length, adjust=False).mean()
    zlma_values = ema + (close - ema)

    if offset != 0:
        zlma_values = zlma_values.shift(offset)
    if "fillna" in kwargs:
        zlma_values = zlma_values.fillna(kwargs["fillna"])

    zlma_values.name = f"ZLMA_{length}"
    zlma_values.category = "overlap"
    return zlma_values
