# -*- coding: utf-8 -*-
"""
Trend Indicators - Advanced (Pure Python implementations)
These require complex state management not supported by cuDF
"""

from typing import Any, Optional
import numpy as np

try:
    from cudf import Series, DataFrame
except ImportError:
    from pandas import Series, DataFrame

from cudf_ta.utils import verify_series, get_offset, to_pandas, to_cudf


def psar(
    high: Series,
    low: Series,
    close: Optional[Series] = None,
    af0: Optional[float] = None,
    af: Optional[float] = None,
    max_af: Optional[float] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[DataFrame]:
    """
    Parabolic Stop and Reverse (PSAR)

    A trend-following indicator that provides entry and exit points.
    Uses iterative state tracking - requires pure Python implementation.

    Calculation:
        SAR(n+1) = SAR(n) + AF × (EP - SAR(n))
        Where:
        - AF (Acceleration Factor) starts at af0 and increases by af each period
        - AF is capped at max_af
        - EP (Extreme Point) is the highest high in uptrend or lowest low in downtrend
        - Trend reverses when price crosses SAR

    Args:
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Optional Series of 'close' prices
        af0: Initial acceleration factor. Default: 0.02
        af: Acceleration increment. Default: 0.02
        max_af: Maximum acceleration factor. Default: 0.2
        offset: How many periods to offset the result. Default: 0

    Returns:
        DataFrame with PSARl (long), PSARs (short), PSARaf, PSARr columns
    """
    af0 = float(af0) if af0 else 0.02
    af = float(af) if af else 0.02
    max_af = float(max_af) if max_af else 0.2

    high = verify_series(high, 2)
    low = verify_series(low, 2)
    offset = get_offset(offset)

    if high is None or low is None:
        return None

    # Convert to pandas for iterative calculation
    high_pd = to_pandas(high)
    low_pd = to_pandas(low)

    n = len(high_pd)

    # Initialize arrays
    psar = np.zeros(n)
    psar_long = np.full(n, np.nan)
    psar_short = np.full(n, np.nan)
    af_values = np.zeros(n)
    trend = np.zeros(n)  # 1 for long, -1 for short
    ep = np.zeros(n)  # Extreme point

    # Initial trend detection
    # Assume long if first close > first open (simplified)
    trend[0] = 1
    psar[0] = low_pd.iloc[0]
    ep[0] = high_pd.iloc[0]
    af_values[0] = af0
    psar_long[0] = psar[0]

    # Calculate PSAR iteratively
    for i in range(1, n):
        # Previous values
        prev_psar = psar[i - 1]
        prev_trend = trend[i - 1]
        prev_ep = ep[i - 1]
        prev_af = af_values[i - 1]

        # Calculate new PSAR
        new_psar = prev_psar + prev_af * (prev_ep - prev_psar)

        # Check for trend reversal
        if prev_trend == 1:  # Long trend
            # In long trend, PSAR should not exceed previous 2 lows
            if i >= 2:
                new_psar = min(new_psar, low_pd.iloc[i - 1], low_pd.iloc[i - 2])

            # Check if trend reversed (low below PSAR)
            if low_pd.iloc[i] < new_psar:
                trend[i] = -1  # Switch to short
                psar[i] = prev_ep  # Start at previous extreme point
                ep[i] = low_pd.iloc[i]
                af_values[i] = af0
                psar_short[i] = psar[i]
            else:
                trend[i] = 1
                psar[i] = new_psar
                # Update extreme point
                if high_pd.iloc[i] > prev_ep:
                    ep[i] = high_pd.iloc[i]
                    af_values[i] = min(prev_af + af, max_af)
                else:
                    ep[i] = prev_ep
                    af_values[i] = prev_af
                psar_long[i] = psar[i]
        else:  # Short trend
            # In short trend, PSAR should not be below previous 2 highs
            if i >= 2:
                new_psar = max(new_psar, high_pd.iloc[i - 1], high_pd.iloc[i - 2])

            # Check if trend reversed (high above PSAR)
            if high_pd.iloc[i] > new_psar:
                trend[i] = 1  # Switch to long
                psar[i] = prev_ep
                ep[i] = high_pd.iloc[i]
                af_values[i] = af0
                psar_long[i] = psar[i]
            else:
                trend[i] = -1
                psar[i] = new_psar
                # Update extreme point
                if low_pd.iloc[i] < prev_ep:
                    ep[i] = low_pd.iloc[i]
                    af_values[i] = min(prev_af + af, max_af)
                else:
                    ep[i] = prev_ep
                    af_values[i] = prev_af
                psar_short[i] = psar[i]

    # Create result DataFrame
    result_df = DataFrame(
        {
            "PSARl": psar_long,
            "PSARs": psar_short,
            "PSARaf": af_values,
            "PSARr": trend,
        },
        index=high_pd.index,
    )

    # Convert back if input was cuDF
    if isinstance(high, Series):
        result_df = to_cudf(result_df)

    # Apply offset
    if offset != 0:
        for col in result_df.columns:
            result_df[col] = result_df[col].shift(offset)

    # Handle fills
    if "fillna" in kwargs:
        result_df = result_df.fillna(kwargs["fillna"])

    result_df.category = "trend"
    return result_df


def supertrend(
    high: Series,
    low: Series,
    close: Series,
    length: Optional[int] = None,
    multiplier: Optional[float] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[DataFrame]:
    """
    SuperTrend Indicator

    A trend-following indicator based on ATR. Very popular in modern trading.
    Uses iterative state tracking for trend direction.

    Calculation:
        Upper Band = (High + Low) / 2 + (multiplier × ATR)
        Lower Band = (High + Low) / 2 - (multiplier × ATR)
        Trend flips when price crosses bands

    Args:
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Series of 'close' prices
        length: ATR period. Default: 10
        multiplier: ATR multiplier. Default: 3.0
        offset: How many periods to offset the result. Default: 0

    Returns:
        DataFrame with SUPERT (trend), SUPERTd (direction),
        SUPERTl (long line), SUPERTs (short line) columns
    """
    length = int(length) if length and length > 0 else 10
    multiplier = float(multiplier) if multiplier else 3.0

    high = verify_series(high, length)
    low = verify_series(low, length)
    close = verify_series(close, length)
    offset = get_offset(offset)

    if any(x is None for x in [high, low, close]):
        return None

    # Convert to pandas
    high_pd = to_pandas(high)
    low_pd = to_pandas(low)
    close_pd = to_pandas(close)

    # Calculate ATR
    tr1 = high_pd - low_pd
    tr2 = abs(high_pd - close_pd.shift(1))
    tr3 = abs(low_pd - close_pd.shift(1))
    tr = np.maximum(np.maximum(tr1, tr2), tr3)
    atr = tr.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()

    # Calculate basic bands
    hl2 = (high_pd + low_pd) / 2
    upper_band = hl2 + (multiplier * atr)
    lower_band = hl2 - (multiplier * atr)

    # Initialize trend and final bands
    n = len(close_pd)
    final_upper = np.zeros(n)
    final_lower = np.zeros(n)
    trend = np.zeros(n)  # 1 for long, -1 for short

    # Initialize first valid value
    first_valid = length
    if first_valid < n:
        final_upper[first_valid] = upper_band.iloc[first_valid]
        final_lower[first_valid] = lower_band.iloc[first_valid]
        trend[first_valid] = (
            1
            if close_pd.iloc[first_valid]
            > (final_upper[first_valid] + final_lower[first_valid]) / 2
            else -1
        )

    # Calculate iteratively
    for i in range(first_valid + 1, n):
        # Update bands
        if (
            upper_band.iloc[i] < final_upper[i - 1]
            or close_pd.iloc[i - 1] > final_upper[i - 1]
        ):
            final_upper[i] = upper_band.iloc[i]
        else:
            final_upper[i] = final_upper[i - 1]

        if (
            lower_band.iloc[i] > final_lower[i - 1]
            or close_pd.iloc[i - 1] < final_lower[i - 1]
        ):
            final_lower[i] = lower_band.iloc[i]
        else:
            final_lower[i] = final_lower[i - 1]

        # Determine trend
        if close_pd.iloc[i] > final_upper[i - 1]:
            trend[i] = 1  # Long
        elif close_pd.iloc[i] < final_lower[i - 1]:
            trend[i] = -1  # Short
        else:
            trend[i] = trend[i - 1]  # Keep previous trend

    # Create lines based on trend
    supert = np.where(trend == 1, final_lower, final_upper)

    result_df = DataFrame(
        {
            f"SUPERT_{length}_{multiplier}": supert,
            f"SUPERTd_{length}_{multiplier}": trend,
            f"SUPERTl_{length}_{multiplier}": final_lower,
            f"SUPERTs_{length}_{multiplier}": final_upper,
        },
        index=close_pd.index,
    )

    # Convert back if needed
    if isinstance(close, Series):
        result_df = to_cudf(result_df)

    # Apply offset
    if offset != 0:
        for col in result_df.columns:
            result_df[col] = result_df[col].shift(offset)

    if "fillna" in kwargs:
        result_df = result_df.fillna(kwargs["fillna"])

    result_df.category = "trend"
    return result_df


def ichimoku(
    high: Series,
    low: Series,
    close: Series,
    tenkan: Optional[int] = None,
    kijun: Optional[int] = None,
    senkou: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[DataFrame]:
    """
    Ichimoku Cloud - Complete Trend System

    A comprehensive indicator showing support/resistance, momentum, and trend direction.
    Includes future projection (Senkou Span is shifted forward).

    Components:
        Tenkan-sen: (highest high + lowest low) / 2 over tenkan period
        Kijun-sen: (highest high + lowest low) / 2 over kijun period
        Senkou Span A: (Tenkan + Kijun) / 2, projected forward
        Senkou Span B: (highest high + lowest low) / 2 over senkou period, projected forward
        Chikou Span: Current close shifted backward

    Args:
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Series of 'close' prices
        tenkan: Tenkan-sen period. Default: 9
        kijun: Kijun-sen period. Default: 26
        senkou: Senkou Span B period. Default: 52
        offset: How many periods to offset the result. Default: 0

    Returns:
        DataFrame with ITS (Tenkan), IKS (Kijun), ISA (Senkou A), ISB (Senkou B),
        ICS (Chikou) columns
    """
    tenkan = int(tenkan) if tenkan and tenkan > 0 else 9
    kijun = int(kijun) if kijun and kijun > 0 else 26
    senkou = int(senkou) if senkou and senkou > 0 else 52

    max_period = max(tenkan, kijun, senkou)
    high = verify_series(high, max_period + kijun)
    low = verify_series(low, max_period + kijun)
    close = verify_series(close, max_period + kijun)
    offset = get_offset(offset)

    if any(x is None for x in [high, low, close]):
        return None

    # Convert to pandas
    high_pd = to_pandas(high)
    low_pd = to_pandas(low)
    close_pd = to_pandas(close)

    # Calculate components
    # Tenkan-sen (Conversion Line): (HH + LL) / 2 for tenkan period
    tenkan_high = high_pd.rolling(window=tenkan, min_periods=tenkan).max()
    tenkan_low = low_pd.rolling(window=tenkan, min_periods=tenkan).min()
    its = (tenkan_high + tenkan_low) / 2

    # Kijun-sen (Base Line): (HH + LL) / 2 for kijun period
    kijun_high = high_pd.rolling(window=kijun, min_periods=kijun).max()
    kijun_low = low_pd.rolling(window=kijun, min_periods=kijun).min()
    iks = (kijun_high + kijun_low) / 2

    # Senkou Span A (Leading Span A): (Tenkan + Kijun) / 2, shifted forward
    isa = ((its + iks) / 2).shift(-kijun)

    # Senkou Span B (Leading Span B): (HH + LL) / 2 for senkou period, shifted forward
    senkou_high = high_pd.rolling(window=senkou, min_periods=senkou).max()
    senkou_low = low_pd.rolling(window=senkou, min_periods=senkou).min()
    isb = ((senkou_high + senkou_low) / 2).shift(-kijun)

    # Chikou Span (Lagging Span): Close shifted backward
    ics = close_pd.shift(kijun)

    result_df = DataFrame(
        {
            f"ITS_{tenkan}": its,
            f"IKS_{kijun}": iks,
            f"ISA_{tenkan}_{kijun}": isa,
            f"ISB_{senkou}": isb,
            f"ICS_{kijun}": ics,
        },
        index=close_pd.index,
    )

    # Convert back if needed
    if isinstance(close, Series):
        result_df = to_cudf(result_df)

    # Apply offset
    if offset != 0:
        for col in result_df.columns:
            result_df[col] = result_df[col].shift(offset)

    if "fillna" in kwargs:
        result_df = result_df.fillna(kwargs["fillna"])

    result_df.category = "trend"
    return result_df


def vwap(
    high: Series,
    low: Series,
    close: Series,
    volume: Series,
    anchor: Optional[str] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Volume Weighted Average Price (VWAP)

    Institutional benchmark price that gives more weight to periods with higher volume.
    Resets based on anchor period (typically daily).

    Calculation:
        Typical Price = (High + Low + Close) / 3
        VWAP = Σ(Typical Price × Volume) / Σ(Volume)

    Args:
        high: Series of 'high' prices
        low: Series of 'low' prices
        close: Series of 'close' prices
        volume: Series of 'volume' values
        anchor: Reset period ('D'=daily, 'W'=weekly, 'M'=monthly). Default: 'D'
        offset: How many periods to offset the result. Default: 0

    Returns:
        Series with VWAP values
    """
    anchor = anchor if anchor else "D"

    high = verify_series(high, 2)
    low = verify_series(low, 2)
    close = verify_series(close, 2)
    volume = verify_series(volume, 2)
    offset = get_offset(offset)

    if any(x is None for x in [high, low, close, volume]):
        return None

    # Convert to pandas for groupby
    high_pd = to_pandas(high)
    low_pd = to_pandas(low)
    close_pd = to_pandas(close)
    volume_pd = to_pandas(volume)

    # Calculate typical price
    typical_price = (high_pd + low_pd + close_pd) / 3

    # Calculate cumulative values by anchor period
    tp_vol = typical_price * volume_pd

    # Create groups based on anchor
    if anchor.upper() == "D":
        # Daily reset - use date
        groups = (
            close_pd.index.date
            if hasattr(close_pd.index, "date")
            else close_pd.index.floor("D")
        )
    elif anchor.upper() == "W":
        groups = close_pd.index.to_period("W")
    elif anchor.upper() == "M":
        groups = close_pd.index.to_period("M")
    else:
        # Default to simple cumulative
        vwap_values = tp_vol.cumsum() / volume_pd.cumsum()
        vwap_values = to_cudf(vwap_values) if isinstance(close, Series) else vwap_values

        if offset != 0:
            vwap_values = vwap_values.shift(offset)
        if "fillna" in kwargs:
            vwap_values = vwap_values.fillna(kwargs["fillna"])

        vwap_values.name = f"VWAP_{anchor}"
        vwap_values.category = "overlap"
        return vwap_values

    # Calculate VWAP by group
    cum_tp_vol = tp_vol.groupby(groups).cumsum()
    cum_vol = volume_pd.groupby(groups).cumsum()
    vwap_values = cum_tp_vol / cum_vol.replace(0, np.nan)

    # Convert back if needed
    vwap_values = to_cudf(vwap_values) if isinstance(close, Series) else vwap_values

    # Apply offset
    if offset != 0:
        vwap_values = vwap_values.shift(offset)
    if "fillna" in kwargs:
        vwap_values = vwap_values.fillna(kwargs["fillna"])

    vwap_values.name = f"VWAP_{anchor}"
    vwap_values.category = "overlap"
    return vwap_values
