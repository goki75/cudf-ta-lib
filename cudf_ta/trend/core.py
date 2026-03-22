# -*- coding: utf-8 -*-
"""
Trend Indicators - GPU-accelerated via cuDF
"""

from typing import Any, Optional
import numpy as np

try:
    from cudf import Series
    from cudf import DataFrame
except ImportError:
    from pandas import Series, DataFrame

from cudf_ta.utils import verify_series, get_offset, non_zero_range


def adx(
    high: Series,
    low: Series,
    close: Series,
    length: Optional[int] = None,
    lensig: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[DataFrame]:
    """
    Average Directional Movement Index (ADX)

    Calculation:
        +DM = high.diff()
        -DM = -low.diff()
        +DM = +DM.where((+DM > -DM) & (+DM > 0), 0)
        -DM = -DM.where((-DM > +DM) & (-DM > 0), 0)

        tr = max(high - low, |high - close.shift()|, |low - close.shift()|)
        atr = tr.ewm(alpha=1/length).mean()

        +DI = 100 * (+DM.ewm(alpha=1/length).mean() / atr)
        -DI = 100 * (-DM.ewm(alpha=1/length).mean() / atr)

        dx = 100 * |+DI - -DI| / (+DI + -DI)
        adx = dx.ewm(alpha=1/lensig).mean()

    Args:
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Series of 'close' prices
        length: Period for DI calculation. Default: 14
        lensig: Period for ADX smoothing. Default: 14
        offset: How many periods to offset the result. Default: 0

    Returns:
        DataFrame with DMP (+DI), DMN (-DI), and ADX columns
    """
    length = int(length) if length and length > 0 else 14
    lensig = int(lensig) if lensig and lensig > 0 else 14

    high = verify_series(high, length)
    low = verify_series(low, length)
    close = verify_series(close, length)
    offset = get_offset(offset)

    if high is None or low is None or close is None:
        return None

    # Calculate +DM and -DM
    diff_high = high.diff()
    diff_low = -low.diff()

    # Calculate directional movements
    pos_dm = diff_high.where((diff_high > diff_low) & (diff_high > 0), 0)
    neg_dm = diff_low.where((diff_low > diff_high) & (diff_low > 0), 0)

    # Calculate True Range
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = tr1.combine(tr2, np.maximum).combine(tr3, np.maximum)

    # Calculate smoothed values
    alpha = 1.0 / length
    atr = tr.ewm(alpha=alpha, min_periods=length, adjust=False).mean()
    pos_dm_smooth = pos_dm.ewm(alpha=alpha, min_periods=length, adjust=False).mean()
    neg_dm_smooth = neg_dm.ewm(alpha=alpha, min_periods=length, adjust=False).mean()

    # Calculate DI+ and DI-
    pos_di = 100 * pos_dm_smooth / atr.replace(0, np.nan)
    neg_di = 100 * neg_dm_smooth / atr.replace(0, np.nan)

    # Calculate DX and ADX
    di_sum = pos_di + neg_di
    di_diff = (pos_di - neg_di).abs()
    dx = 100 * di_diff / di_sum.replace(0, np.nan)

    adx_values = dx.ewm(alpha=1.0 / lensig, min_periods=lensig, adjust=False).mean()

    # Apply offset
    if offset != 0:
        pos_di = pos_di.shift(offset)
        neg_di = neg_di.shift(offset)
        adx_values = adx_values.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        pos_di = pos_di.fillna(kwargs["fillna"])
        neg_di = neg_di.fillna(kwargs["fillna"])
        adx_values = adx_values.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            pos_di = pos_di.ffill()
            neg_di = neg_di.ffill()
            adx_values = adx_values.ffill()
        elif kwargs["fill_method"] == "bfill":
            pos_di = pos_di.bfill()
            neg_di = neg_di.bfill()
            adx_values = adx_values.bfill()

    # Create result DataFrame
    result = DataFrame(
        {
            f"ADX_{length}_{lensig}": adx_values,
            f"DMP_{length}_{lensig}": pos_di,
            f"DMN_{length}_{lensig}": neg_di,
        }
    )

    result.category = "trend"

    return result


def aroon(
    high: Series,
    low: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[DataFrame]:
    """
    Aroon Oscillator

    Calculation:
        aroon_up = 100 * (length - periods_since_high) / length
        aroon_down = 100 * (length - periods_since_low) / length

    Args:
        high: Series of 'high' prices
        low: Series of 'low' prices
        length: Period. Default: 14
        offset: How many periods to offset the result. Default: 0

    Returns:
        DataFrame with AROONU (up), AROOND (down), and AROONOSC (oscillator) columns
    """
    length = int(length) if length and length > 0 else 14

    high = verify_series(high, length)
    low = verify_series(low, length)
    offset = get_offset(offset)

    if high is None or low is None:
        return None

    # For cuDF/pandas we use rolling operations to find the relative position
    # of the highest high and lowest low in the window

    # Calculate rolling max and min
    rolling_max = high.rolling(window=length + 1, min_periods=length + 1).max()
    rolling_min = low.rolling(window=length + 1, min_periods=length + 1).min()

    # Use expanding count to get position from end
    # This is a simplified approach - full implementation would require argmax/argmin
    # which are not directly available in cuDF rolling

    # Alternative: use cumulative maximum approach
    # For now, we'll use a simplified rolling approach
    aroon_up = 100 * (
        high.rolling(window=length).apply(
            lambda x: (length - 1 - x.argmax()) / length, raw=True
        )
    )
    aroon_down = 100 * (
        low.rolling(window=length).apply(
            lambda x: (length - 1 - x.argmin()) / length, raw=True
        )
    )

    # Calculate oscillator
    aroon_osc = aroon_up - aroon_down

    # Apply offset
    if offset != 0:
        aroon_up = aroon_up.shift(offset)
        aroon_down = aroon_down.shift(offset)
        aroon_osc = aroon_osc.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        aroon_up = aroon_up.fillna(kwargs["fillna"])
        aroon_down = aroon_down.fillna(kwargs["fillna"])
        aroon_osc = aroon_osc.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            aroon_up = aroon_up.ffill()
            aroon_down = aroon_down.ffill()
            aroon_osc = aroon_osc.ffill()
        elif kwargs["fill_method"] == "bfill":
            aroon_up = aroon_up.bfill()
            aroon_down = aroon_down.bfill()
            aroon_osc = aroon_osc.bfill()

    # Create result DataFrame
    result = DataFrame(
        {
            f"AROONU_{length}": aroon_up,
            f"AROOND_{length}": aroon_down,
            f"AROONOSC_{length}": aroon_osc,
        }
    )

    result.category = "trend"

    return result


def vortex(
    high: Series,
    low: Series,
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[DataFrame]:
    """
    Vortex Indicator

    Calculation:
        vm_plus = |high - low.shift(1)|
        vm_minus = |low - high.shift(1)|
        tr = max(high - low, |high - close.shift(1)|, |low - close.shift(1)|)

        vi_plus = vm_plus.rolling(length).sum() / tr.rolling(length).sum()
        vi_minus = vm_minus.rolling(length).sum() / tr.rolling(length).sum()

    Args:
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Series of 'close' prices
        length: Period. Default: 14
        offset: How many periods to offset the result. Default: 0

    Returns:
        DataFrame with VIP (VI+) and VIM (VI-) columns
    """
    length = int(length) if length and length > 0 else 14

    high = verify_series(high, length)
    low = verify_series(low, length)
    close = verify_series(close, length)
    offset = get_offset(offset)

    if high is None or low is None or close is None:
        return None

    # Calculate VM+ and VM-
    vm_plus = (high - low.shift(1)).abs()
    vm_minus = (low - high.shift(1)).abs()

    # Calculate True Range
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = tr1.combine(tr2, np.maximum).combine(tr3, np.maximum)

    # Calculate Vortex Indicator
    vm_plus_sum = vm_plus.rolling(window=length, min_periods=length).sum()
    vm_minus_sum = vm_minus.rolling(window=length, min_periods=length).sum()
    tr_sum = tr.rolling(window=length, min_periods=length).sum()

    vi_plus = vm_plus_sum / tr_sum.replace(0, np.nan)
    vi_minus = vm_minus_sum / tr_sum.replace(0, np.nan)

    # Apply offset
    if offset != 0:
        vi_plus = vi_plus.shift(offset)
        vi_minus = vi_minus.shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        vi_plus = vi_plus.fillna(kwargs["fillna"])
        vi_minus = vi_minus.fillna(kwargs["fillna"])
    if "fill_method" in kwargs:
        if kwargs["fill_method"] == "ffill":
            vi_plus = vi_plus.ffill()
            vi_minus = vi_minus.ffill()
        elif kwargs["fill_method"] == "bfill":
            vi_plus = vi_plus.bfill()
            vi_minus = vi_minus.bfill()

    # Create result DataFrame
    result = DataFrame(
        {
            f"VIP_{length}": vi_plus,
            f"VIM_{length}": vi_minus,
        }
    )

    result.category = "trend"

    return result
