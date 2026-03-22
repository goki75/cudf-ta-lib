# -*- coding: utf-8 -*-
"""
Overlap Studies - Price Transforms (cuDF-compatible)
"""

from typing import Any, Optional
import numpy as np

try:
    from cudf import Series
except ImportError:
    from pandas import Series

from cudf_ta.utils import verify_series, get_offset


def hl2(
    high: Series, low: Series, offset: Optional[int] = None, **kwargs: Any
) -> Optional[Series]:
    """High-Low Average: (high + low) / 2"""
    high = verify_series(high, 1)
    low = verify_series(low, 1)
    offset = get_offset(offset)

    if high is None or low is None:
        return None

    hl2_values = (high + low) / 2

    if offset != 0:
        hl2_values = hl2_values.shift(offset)
    if "fillna" in kwargs:
        hl2_values = hl2_values.fillna(kwargs["fillna"])

    hl2_values.name = "HL2"
    hl2_values.category = "overlap"
    return hl2_values


def hlc3(
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """High-Low-Close Average: (high + low + close) / 3"""
    high = verify_series(high, 1)
    low = verify_series(low, 1)
    close = verify_series(close, 1)
    offset = get_offset(offset)

    if high is None or low is None or close is None:
        return None

    hlc3_values = (high + low + close) / 3

    if offset != 0:
        hlc3_values = hlc3_values.shift(offset)
    if "fillna" in kwargs:
        hlc3_values = hlc3_values.fillna(kwargs["fillna"])

    hlc3_values.name = "HLC3"
    hlc3_values.category = "overlap"
    return hlc3_values


def ohlc4(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Open-High-Low-Close Average: (open + high + low + close) / 4"""
    open_ = verify_series(open_, 1)
    high = verify_series(high, 1)
    low = verify_series(low, 1)
    close = verify_series(close, 1)
    offset = get_offset(offset)

    if any(x is None for x in [open_, high, low, close]):
        return None

    ohlc4_values = (open_ + high + low + close) / 4

    if offset != 0:
        ohlc4_values = ohlc4_values.shift(offset)
    if "fillna" in kwargs:
        ohlc4_values = ohlc4_values.fillna(kwargs["fillna"])

    ohlc4_values.name = "OHLC4"
    ohlc4_values.category = "overlap"
    return ohlc4_values


def wcp(
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """Weighted Close Price: (high + low + 2*close) / 4"""
    high = verify_series(high, 1)
    low = verify_series(low, 1)
    close = verify_series(close, 1)
    offset = get_offset(offset)

    if any(x is None for x in [high, low, close]):
        return None

    wcp_values = (high + low + 2 * close) / 4

    if offset != 0:
        wcp_values = wcp_values.shift(offset)
    if "fillna" in kwargs:
        wcp_values = wcp_values.fillna(kwargs["fillna"])

    wcp_values.name = "WCP"
    wcp_values.category = "overlap"
    return wcp_values
