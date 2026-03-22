# -*- coding: utf-8 -*-
"""
Momentum Indicators - Complex (Pure Python)
These indicators require iterative state or complex logic not supported by cuDF
"""

from typing import Any, Optional
import numpy as np

try:
    from cudf import Series
except ImportError:
    from pandas import Series

from cudf_ta.utils import verify_series, get_offset, to_pandas, to_cudf


def kst(
    close: Series,
    roc1: Optional[int] = None,
    roc2: Optional[int] = None,
    roc3: Optional[int] = None,
    roc4: Optional[int] = None,
    sma1: Optional[int] = None,
    sma2: Optional[int] = None,
    sma3: Optional[int] = None,
    sma4: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Know Sure Thing (Pure Python)

    Weighted sum of smoothed ROCs with different periods
    """
    roc1 = int(roc1) if roc1 else 10
    roc2 = int(roc2) if roc2 else 15
    roc3 = int(roc3) if roc3 else 20
    roc4 = int(roc4) if roc4 else 30
    sma1 = int(sma1) if sma1 else 10
    sma2 = int(sma2) if sma2 else 10
    sma3 = int(sma3) if sma3 else 10
    sma4 = int(sma4) if sma4 else 15

    max_len = max(roc1 + sma1, roc2 + sma2, roc3 + sma3, roc4 + sma4)
    close = verify_series(close, max_len)
    offset = get_offset(offset)

    if close is None:
        return None

    close_pd = to_pandas(close)

    # Calculate ROCs
    roc_vals = []
    for roc_len, sma_len in [(roc1, sma1), (roc2, sma2), (roc3, sma3), (roc4, sma4)]:
        roc = close_pd.pct_change(roc_len) * 100
        roc_sma = roc.rolling(window=sma_len, min_periods=sma_len).mean()
        roc_vals.append(roc_sma)

    # Weighted sum
    weights = [1, 2, 3, 4]
    kst_values = sum(w * r for w, r in zip(weights, roc_vals))

    kst_values = to_cudf(kst_values) if isinstance(close, Series) else kst_values

    if offset != 0:
        kst_values = kst_values.shift(offset)
    if "fillna" in kwargs:
        kst_values = kst_values.fillna(kwargs["fillna"])

    kst_values.name = f"KST_{roc1}_{roc2}_{roc3}_{roc4}"
    kst_values.category = "momentum"
    return kst_values


def coppock(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Coppock Curve (Pure Python)

    Weighted moving average of two ROCs
    """
    length = int(length) if length and length > 0 else 10
    close = verify_series(close, 14 + 11 + length)
    offset = get_offset(offset)

    if close is None:
        return None

    close_pd = to_pandas(close)

    # Two ROCs
    roc14 = close_pd.pct_change(14) * 100
    roc11 = close_pd.pct_change(11) * 100

    # Sum and WMA
    roc_sum = roc14 + roc11
    weights = np.arange(1, length + 1)
    coppock_values = roc_sum.rolling(window=length, min_periods=length).apply(
        lambda x: np.dot(x, weights) / weights.sum(), raw=True
    )

    coppock_values = (
        to_cudf(coppock_values) if isinstance(close, Series) else coppock_values
    )

    if offset != 0:
        coppock_values = coppock_values.shift(offset)
    if "fillna" in kwargs:
        coppock_values = coppock_values.fillna(kwargs["fillna"])

    coppock_values.name = f"COPPOCK_{length}"
    coppock_values.category = "momentum"
    return coppock_values


def dm(
    high: Series,
    low: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Directional Movement (Pure Python)

    Complex conditional logic for +DM/-DM
    """
    length = int(length) if length and length > 0 else 14
    high = verify_series(high, length)
    low = verify_series(low, length)
    offset = get_offset(offset)

    if high is None or low is None:
        return None

    high_pd = to_pandas(high)
    low_pd = to_pandas(low)

    # Calculate +DM and -DM with conditions
    plus_dm = high_pd.diff()
    minus_dm = -low_pd.diff()

    # Apply conditions
    plus_dm = np.where((plus_dm > minus_dm) & (plus_dm > 0), plus_dm, 0)
    minus_dm = np.where((minus_dm > plus_dm) & (minus_dm > 0), minus_dm, 0)

    plus_dm = Series(plus_dm, index=high_pd.index)
    minus_dm = Series(minus_dm, index=low_pd.index)

    # Smooth with Wilder's method
    plus_di = (
        100 * plus_dm.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    )
    minus_di = (
        100 * minus_dm.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    )

    plus_di = to_cudf(plus_di) if isinstance(high, Series) else plus_di
    minus_di = to_cudf(minus_di) if isinstance(low, Series) else minus_di

    if offset != 0:
        plus_di = plus_di.shift(offset)
        minus_di = minus_di.shift(offset)
    if "fillna" in kwargs:
        plus_di = plus_di.fillna(kwargs["fillna"])
        minus_di = minus_di.fillna(kwargs["fillna"])

    try:
        import cudf

        if isinstance(high, cudf.Series):
            from cudf import DataFrame
        else:
            raise ImportError
    except ImportError:
        from pandas import DataFrame

    result = DataFrame(
        {
            f"DM+_{length}": plus_di,
            f"DM-_{length}": minus_di,
        }
    )
    result.category = "momentum"
    return result


def slope(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Slope - Rolling linear regression slope (Pure Python)
    """
    length = int(length) if length and length > 0 else 14
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    close_pd = to_pandas(close)

    def calc_slope(x):
        if len(x) < 2:
            return np.nan
        x_vals = np.arange(len(x))
        return np.polyfit(x_vals, x, 1)[0]

    slope_values = close_pd.rolling(window=length, min_periods=length).apply(
        calc_slope, raw=True
    )

    slope_values = to_cudf(slope_values) if isinstance(close, Series) else slope_values

    if offset != 0:
        slope_values = slope_values.shift(offset)
    if "fillna" in kwargs:
        slope_values = slope_values.fillna(kwargs["fillna"])

    slope_values.name = f"SLOPE_{length}"
    slope_values.category = "momentum"
    return slope_values
