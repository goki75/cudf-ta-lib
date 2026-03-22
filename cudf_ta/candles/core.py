# -*- coding: utf-8 -*-
"""
Candlestick Patterns - GPU-accelerated patterns only
"""

from typing import Any, Optional
import numpy as np

try:
    from cudf import Series
    from cudf import DataFrame
except ImportError:
    from pandas import Series, DataFrame

from cudf_ta.utils import verify_series, get_offset


def ha(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[DataFrame]:
    """
    Heikin Ashi

    Calculation:
        ha_close = (open + high + low + close) / 4
        ha_open = (prev_ha_open + prev_ha_close) / 2
        ha_high = max(high, ha_open, ha_close)
        ha_low = min(low, ha_open, ha_close)

    Args:
        open_: Series of 'open' prices
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Series of 'close' prices
        offset: How many periods to offset the result. Default: 0

    Returns:
        DataFrame with HA_open, HA_high, HA_low, HA_close columns
    """
    open_ = verify_series(open_, 2)
    high = verify_series(high, 2)
    low = verify_series(low, 2)
    close = verify_series(close, 2)
    offset = get_offset(offset)

    if open_ is None or high is None or low is None or close is None:
        return None

    # Calculate Heikin Ashi close
    ha_close = (open_ + high + low + close) / 4

    # Calculate Heikin Ashi open using cumulative approach
    ha_open = ha_close.copy()

    # For first element, use simple average
    # For subsequent elements, use (prev_ha_open + prev_ha_close) / 2
    # This requires iterative calculation which is done element-wise

    # Since cuDF doesn't support iterative state well, we'll use pandas-compatible approach
    # Initialize first value
    ha_open.iloc[0] = (open_.iloc[0] + close.iloc[0]) / 2

    # Calculate iteratively for the rest
    for i in range(1, len(ha_close)):
        ha_open.iloc[i] = (ha_open.iloc[i - 1] + ha_close.iloc[i - 1]) / 2

    # Calculate Heikin Ashi high and low
    ha_high = high.combine(ha_open, np.maximum).combine(ha_close, np.maximum)
    ha_low = low.combine(ha_open, np.minimum).combine(ha_close, np.minimum)

    # Apply offset
    if offset != 0:
        ha_open = ha_open.shift(offset)
        ha_high = ha_high.shift(offset)
        ha_low = ha_low.shift(offset)
        ha_close = ha_close.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        ha_open = ha_open.fillna(kwargs["fillna"])
        ha_high = ha_high.fillna(kwargs["fillna"])
        ha_low = ha_low.fillna(kwargs["fillna"])
        ha_close = ha_close.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            ha_open = ha_open.ffill()
            ha_high = ha_high.ffill()
            ha_low = ha_low.ffill()
            ha_close = ha_close.ffill()
        elif kwargs["fill_method"] == "bfill":
            ha_open = ha_open.bfill()
            ha_high = ha_high.bfill()
            ha_low = ha_low.bfill()
            ha_close = ha_close.bfill()

    # Create result DataFrame
    result = DataFrame(
        {
            "HA_open": ha_open,
            "HA_high": ha_high,
            "HA_low": ha_low,
            "HA_close": ha_close,
        }
    )

    result.category = "candles"

    return result


def cdl_doji(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    length: Optional[int] = None,
    threshold: Optional[float] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Doji Pattern

    A doji occurs when the open and close are very close together,
    indicating indecision in the market.

    Calculation:
        body = |close - open|
        range = high - low
        doji = body <= threshold * range

    Args:
        open_: Series of 'open' prices
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Series of 'close' prices
        length: Not used, for consistency
        threshold: Body/range ratio threshold. Default: 0.1 (10%)
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with 1 for doji, 0 otherwise
    """
    threshold = float(threshold) if threshold else 0.1

    open_ = verify_series(open_, 1)
    high = verify_series(high, 1)
    low = verify_series(low, 1)
    close = verify_series(close, 1)
    offset = get_offset(offset)

    if open_ is None or high is None or low is None or close is None:
        return None

    # Calculate body and range
    body = (close - open_).abs()
    range_ = high - low

    # Avoid division by zero
    range_ = range_.replace(0, np.nan)

    # Identify doji
    doji = body <= (threshold * range_)

    # Convert to integer (1 for doji, 0 otherwise)
    doji = doji.astype(int)

    # Apply offset
    if offset != 0:
        doji = doji.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        doji = doji.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            doji = doji.ffill()
        elif kwargs["fill_method"] == "bfill":
            doji = doji.bfill()

    doji.name = f"CDL_DOJI_{threshold}"
    doji.category = "candles"

    return doji
