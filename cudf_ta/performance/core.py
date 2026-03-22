# -*- coding: utf-8 -*-
"""
Performance Indicators - GPU-accelerated via cuDF
"""

from typing import Any, Optional
import numpy as np

try:
    from cudf import Series
    from cudf import DataFrame
except ImportError:
    from pandas import Series, DataFrame

from cudf_ta.utils import verify_series, get_offset


def log_return(
    close: Series,
    length: Optional[int] = None,
    cumulative: bool = False,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Log Return

    Calculation:
        log_return = log(close / close.shift(length))

    Args:
        close: Series of 'close' prices
        length: Period. Default: 1
        cumulative: If True, return cumulative log returns. Default: False
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with log return values
    """
    length = int(length) if length and length > 0 else 1
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate log return
    log_ret = np.log(close / close.shift(length))

    # Cumulative if requested
    if cumulative:
        log_ret = log_ret.cumsum()

    # Apply offset
    if offset != 0:
        log_ret = log_ret.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        log_ret = log_ret.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            log_ret = log_ret.ffill()
        elif kwargs["fill_method"] == "bfill":
            log_ret = log_ret.bfill()

    suffix = "c" if cumulative else ""
    log_ret.name = f"LOGRET_{length}{suffix}"
    log_ret.category = "performance"

    return log_ret


def percent_return(
    close: Series,
    length: Optional[int] = None,
    cumulative: bool = False,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Percent Return

    Calculation:
        pct_return = (close - close.shift(length)) / close.shift(length)

    Args:
        close: Series of 'close' prices
        length: Period. Default: 1
        cumulative: If True, return cumulative percent returns. Default: False
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with percent return values
    """
    length = int(length) if length and length > 0 else 1
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate percent return
    pct_ret = (close - close.shift(length)) / close.shift(length)

    # Cumulative if requested
    if cumulative:
        pct_ret = (1 + pct_ret).cumprod() - 1

    # Apply offset
    if offset != 0:
        pct_ret = pct_ret.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        pct_ret = pct_ret.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            pct_ret = pct_ret.ffill()
        elif kwargs["fill_method"] == "bfill":
            pct_ret = pct_ret.bfill()

    suffix = "c" if cumulative else ""
    pct_ret.name = f"PCTRET_{length}{suffix}"
    pct_ret.category = "performance"

    return pct_ret


def drawdown(
    close: Series, offset: Optional[int] = None, **kwargs: Any
) -> Optional[DataFrame]:
    """
    Drawdown

    Calculation:
        peak = close.cummax()
        drawdown = (close - peak) / peak
        max_drawdown = drawdown.min()

    Args:
        close: Series of 'close' prices
        offset: How many periods to offset the result. Default: 0

    Returns:
        DataFrame with DD (drawdown) and MDD (max drawdown) columns
    """
    close = verify_series(close, 2)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate cumulative maximum (peak)
    peak = close.cummax()

    # Calculate drawdown
    drawdown_values = (close - peak) / peak

    # Calculate max drawdown (cumulative minimum of drawdown)
    max_drawdown = drawdown_values.cummin()

    # Apply offset
    if offset != 0:
        drawdown_values = drawdown_values.shift(offset)
        max_drawdown = max_drawdown.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        drawdown_values = drawdown_values.fillna(kwargs["fillna"])
        max_drawdown = max_drawdown.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            drawdown_values = drawdown_values.ffill()
            max_drawdown = max_drawdown.ffill()
        elif kwargs["fill_method"] == "bfill":
            drawdown_values = drawdown_values.bfill()
            max_drawdown = max_drawdown.bfill()

    # Create result DataFrame
    result = DataFrame(
        {
            "DD": drawdown_values,
            "MDD": max_drawdown,
        }
    )

    result.category = "performance"

    return result
