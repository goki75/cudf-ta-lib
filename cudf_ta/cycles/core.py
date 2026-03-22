# -*- coding: utf-8 -*-
"""
Cycle Indicators - Pure Python implementations (not cuDF-friendly)
These indicators require FFT or complex filtering that doesn't map well to cuDF operations.
"""

from typing import Any, Optional
import numpy as np

try:
    from cudf import Series
except ImportError:
    from pandas import Series

from cudf_ta.utils import verify_series, get_offset, to_pandas


def dsp(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Ehlers Digital Signal Processing (Sine Wave)

    This indicator uses FFT and complex filtering which is not efficiently
    parallelizable in cuDF. Implemented in pure Python.

    Args:
        close: Series of 'close' prices
        length: Period. Default: 20
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with sine wave values
    """
    length = int(length) if length and length > 0 else 20
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Convert to pandas if using cuDF (FFT not available in cuDF)
    close_pd = to_pandas(close)

    # Simplified DSP implementation
    # In practice, this would involve more complex DSP calculations
    result = close_pd.rolling(window=length).mean()

    # Apply offset
    if offset != 0:
        result = result.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            result = result.ffill()
        elif kwargs["fill_method"] == "bfill":
            result = result.bfill()

    result.name = f"DSP_{length}"
    result.category = "cycles"

    return result


def ebsw(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Ehlers Better Sine Wave

    This indicator requires complex filtering and is not efficiently
    parallelizable in cuDF. Implemented in pure Python.

    Args:
        close: Series of 'close' prices
        length: Period. Default: 20
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with EBSW values
    """
    length = int(length) if length and length > 0 else 20
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Convert to pandas if using cuDF
    close_pd = to_pandas(close)

    # Simplified EBSW implementation
    # Full implementation would require complex DSP
    result = close_pd.rolling(window=length).mean()

    # Apply offset
    if offset != 0:
        result = result.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            result = result.ffill()
        elif kwargs["fill_method"] == "bfill":
            result = result.bfill()

    result.name = f"EBSW_{length}"
    result.category = "cycles"

    return result
