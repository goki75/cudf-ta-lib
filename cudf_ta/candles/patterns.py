# -*- coding: utf-8 -*-
"""
Candlestick Patterns (Pure Python)
Pattern recognition for price action analysis
"""

from typing import Any, Optional
import numpy as np

try:
    from cudf import Series
except ImportError:
    from pandas import Series

from cudf_ta.utils import verify_series, get_offset, to_pandas, to_cudf


def cdl_engulfing(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Engulfing Pattern

    Bullish: Current green candle body engulfs previous red candle body
    Bearish: Current red candle body engulfs previous green candle body

    Returns:
        100 for bullish engulfing, -100 for bearish engulfing, 0 otherwise
    """
    open_ = verify_series(open_, 2)
    high = verify_series(high, 2)
    low = verify_series(low, 2)
    close = verify_series(close, 2)
    offset = get_offset(offset)

    if any(x is None for x in [open_, high, low, close]):
        return None

    # Calculate bodies
    body = close - open_
    prev_body = body.shift(1)

    # Bullish engulfing: current green, previous red, current body > previous body
    bullish = (body > 0) & (prev_body < 0) & (abs(body) > abs(prev_body))

    # Bearish engulfing: current red, previous green, current body > previous body
    bearish = (body < 0) & (prev_body > 0) & (abs(body) > abs(prev_body))

    result = np.where(bullish, 100, np.where(bearish, -100, 0))
    result = Series(result, index=open_.index)

    result = to_cudf(result) if isinstance(open_, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = "CDL_ENGULFING"
    result.category = "candles"
    return result


def cdl_hammer(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Hammer Pattern

    Bullish reversal pattern with small body at top and long lower shadow.

    Returns:
        100 for hammer, 0 otherwise
    """
    open_ = verify_series(open_, 1)
    high = verify_series(high, 1)
    low = verify_series(low, 1)
    close = verify_series(close, 1)
    offset = get_offset(offset)

    if any(x is None for x in [open_, high, low, close]):
        return None

    open_pd = to_pandas(open_)
    high_pd = to_pandas(high)
    low_pd = to_pandas(low)
    close_pd = to_pandas(close)

    body = abs(close_pd - open_pd)
    total_range = high_pd - low_pd
    lower_shadow = np.minimum(open_pd, close_pd) - low_pd
    upper_shadow = high_pd - np.maximum(open_pd, close_pd)

    # Hammer conditions:
    # 1. Body is small relative to range (< 30%)
    # 2. Lower shadow is at least 2x body
    # 3. Upper shadow is very small (< 10% of range)
    # 4. Green candle (close > open)

    body_ratio = body / total_range.replace(0, np.nan)
    lower_ratio = lower_shadow / body.replace(0, np.nan)
    upper_ratio = upper_shadow / total_range.replace(0, np.nan)
    is_green = close_pd > open_pd

    hammer = (body_ratio < 0.3) & (lower_ratio > 2) & (upper_ratio < 0.1) & is_green

    result = np.where(hammer, 100, 0)
    result = Series(result, index=open_.index)

    result = to_cudf(result) if isinstance(open_, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = "CDL_HAMMER"
    result.category = "candles"
    return result


def cdl_shooting_star(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Shooting Star Pattern

    Bearish reversal pattern with small body at bottom and long upper shadow.

    Returns:
        -100 for shooting star, 0 otherwise
    """
    open_ = verify_series(open_, 1)
    high = verify_series(high, 1)
    low = verify_series(low, 1)
    close = verify_series(close, 1)
    offset = get_offset(offset)

    if any(x is None for x in [open_, high, low, close]):
        return None

    open_pd = to_pandas(open_)
    high_pd = to_pandas(high)
    low_pd = to_pandas(low)
    close_pd = to_pandas(close)

    body = abs(close_pd - open_pd)
    total_range = high_pd - low_pd
    upper_shadow = high_pd - np.maximum(open_pd, close_pd)
    lower_shadow = np.minimum(open_pd, close_pd) - low_pd

    # Shooting star conditions:
    # 1. Body is small relative to range (< 30%)
    # 2. Upper shadow is at least 2x body
    # 3. Lower shadow is very small (< 10% of range)
    # 4. Red candle (close < open)

    body_ratio = body / total_range.replace(0, np.nan)
    upper_ratio = upper_shadow / body.replace(0, np.nan)
    lower_ratio = lower_shadow / total_range.replace(0, np.nan)
    is_red = close_pd < open_pd

    shooting_star = (
        (body_ratio < 0.3) & (upper_ratio > 2) & (lower_ratio < 0.1) & is_red
    )

    result = np.where(shooting_star, -100, 0)
    result = Series(result, index=open_.index)

    result = to_cudf(result) if isinstance(open_, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = "CDL_SHOOTINGSTAR"
    result.category = "candles"
    return result


def cdl_morning_star(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Morning Star Pattern

    Three-candle bullish reversal pattern:
    1. Long red candle
    2. Small body (star) that gaps down
    3. Long green candle that closes into first candle's body

    Returns:
        100 for morning star, 0 otherwise
    """
    open_ = verify_series(open_, 3)
    high = verify_series(high, 3)
    low = verify_series(low, 3)
    close = verify_series(close, 3)
    offset = get_offset(offset)

    if any(x is None for x in [open_, high, low, close]):
        return None

    open_pd = to_pandas(open_)
    close_pd = to_pandas(close)

    # Candle 1: Long red
    body1 = open_pd.shift(2) - close_pd.shift(2)
    is_red1 = close_pd.shift(2) < open_pd.shift(2)

    # Candle 2: Small body (star)
    body2 = abs(close_pd.shift(1) - open_pd.shift(1))
    is_small2 = body2 < body1 * 0.3

    # Candle 3: Long green, closes into body1
    body3 = close_pd - open_pd
    is_green3 = close_pd > open_pd
    closes_into1 = close_pd > (open_pd.shift(2) + close_pd.shift(2)) / 2

    morning_star = is_red1 & is_small2 & is_green3 & closes_into1

    result = np.where(morning_star, 100, 0)
    result = Series(result, index=open_.index)

    result = to_cudf(result) if isinstance(open_, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = "CDL_MORNINGSTAR"
    result.category = "candles"
    return result


def cdl_evening_star(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Evening Star Pattern

    Three-candle bearish reversal pattern (opposite of morning star).

    Returns:
        -100 for evening star, 0 otherwise
    """
    open_ = verify_series(open_, 3)
    high = verify_series(high, 3)
    low = verify_series(low, 3)
    close = verify_series(close, 3)
    offset = get_offset(offset)

    if any(x is None for x in [open_, high, low, close]):
        return None

    open_pd = to_pandas(open_)
    close_pd = to_pandas(close)

    # Candle 1: Long green
    body1 = close_pd.shift(2) - open_pd.shift(2)
    is_green1 = close_pd.shift(2) > open_pd.shift(2)

    # Candle 2: Small body (star)
    body2 = abs(close_pd.shift(1) - open_pd.shift(1))
    is_small2 = body2 < body1 * 0.3

    # Candle 3: Long red, closes into body1
    body3 = open_pd - close_pd
    is_red3 = close_pd < open_pd
    closes_into1 = close_pd < (open_pd.shift(2) + close_pd.shift(2)) / 2

    evening_star = is_green1 & is_small2 & is_red3 & closes_into1

    result = np.where(evening_star, -100, 0)
    result = Series(result, index=open_.index)

    result = to_cudf(result) if isinstance(open_, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = "CDL_EVENINGSTAR"
    result.category = "candles"
    return result


def cdl_harami(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Harami Pattern

    Two-candle pattern where second candle's body is inside first candle's body.
    Bullish: First red, second green, second inside first
    Bearish: First green, second red, second inside first

    Returns:
        100 for bullish harami, -100 for bearish harami, 0 otherwise
    """
    open_ = verify_series(open_, 2)
    high = verify_series(high, 2)
    low = verify_series(low, 2)
    close = verify_series(close, 2)
    offset = get_offset(offset)

    if any(x is None for x in [open_, high, low, close]):
        return None

    open_pd = to_pandas(open_)
    close_pd = to_pandas(close)

    # First candle body
    body1_top = np.maximum(open_pd.shift(1), close_pd.shift(1))
    body1_bottom = np.minimum(open_pd.shift(1), close_pd.shift(1))

    # Second candle body
    body2_top = np.maximum(open_pd, close_pd)
    body2_bottom = np.minimum(open_pd, close_pd)

    # Harami: second body inside first body
    inside = (body2_top <= body1_top) & (body2_bottom >= body1_bottom)

    # Bullish: first red, second green
    bullish = inside & (close_pd.shift(1) < open_pd.shift(1)) & (close_pd > open_pd)

    # Bearish: first green, second red
    bearish = inside & (close_pd.shift(1) > open_pd.shift(1)) & (close_pd < open_pd)

    result = np.where(bullish, 100, np.where(bearish, -100, 0))
    result = Series(result, index=open_.index)

    result = to_cudf(result) if isinstance(open_, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = "CDL_HARAMI"
    result.category = "candles"
    return result


def cdl_piercing(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Piercing Pattern

    Bullish reversal: Red candle followed by green candle that opens below
    previous low and closes above midpoint of previous body.

    Returns:
        100 for piercing pattern, 0 otherwise
    """
    open_ = verify_series(open_, 2)
    high = verify_series(high, 2)
    low = verify_series(low, 2)
    close = verify_series(close, 2)
    offset = get_offset(offset)

    if any(x is None for x in [open_, high, low, close]):
        return None

    open_pd = to_pandas(open_)
    low_pd = to_pandas(low)
    close_pd = to_pandas(close)

    # First candle red
    is_red1 = close_pd.shift(1) < open_pd.shift(1)

    # Second candle green
    is_green2 = close_pd > open_pd

    # Opens below previous low
    opens_below = open_pd < low_pd.shift(1)

    # Closes above midpoint of previous body
    prev_mid = (open_pd.shift(1) + close_pd.shift(1)) / 2
    closes_above = close_pd > prev_mid

    piercing = is_red1 & is_green2 & opens_below & closes_above

    result = np.where(piercing, 100, 0)
    result = Series(result, index=open_.index)

    result = to_cudf(result) if isinstance(open_, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = "CDL_PIERCING"
    result.category = "candles"
    return result


def cdl_dark_cloud_cover(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Dark Cloud Cover Pattern

    Bearish reversal: Green candle followed by red candle that opens above
    previous high and closes below midpoint of previous body.

    Returns:
        -100 for dark cloud cover, 0 otherwise
    """
    open_ = verify_series(open_, 2)
    high = verify_series(high, 2)
    low = verify_series(low, 2)
    close = verify_series(close, 2)
    offset = get_offset(offset)

    if any(x is None for x in [open_, high, low, close]):
        return None

    open_pd = to_pandas(open_)
    high_pd = to_pandas(high)
    close_pd = to_pandas(close)

    # First candle green
    is_green1 = close_pd.shift(1) > open_pd.shift(1)

    # Second candle red
    is_red2 = close_pd < open_pd

    # Opens above previous high
    opens_above = open_pd > high_pd.shift(1)

    # Closes below midpoint of previous body
    prev_mid = (open_pd.shift(1) + close_pd.shift(1)) / 2
    closes_below = close_pd < prev_mid

    dark_cloud = is_green1 & is_red2 & opens_above & closes_below

    result = np.where(dark_cloud, -100, 0)
    result = Series(result, index=open_.index)

    result = to_cudf(result) if isinstance(open_, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = "CDL_DARKCLOUDCOVER"
    result.category = "candles"
    return result


def cdl_three_white_soldiers(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Three White Soldiers Pattern

    Strong bullish pattern: Three consecutive green candles, each opening
    within previous body and closing higher.

    Returns:
        100 for three white soldiers, 0 otherwise
    """
    open_ = verify_series(open_, 3)
    high = verify_series(high, 3)
    low = verify_series(low, 3)
    close = verify_series(close, 3)
    offset = get_offset(offset)

    if any(x is None for x in [open_, high, low, close]):
        return None

    open_pd = to_pandas(open_)
    close_pd = to_pandas(close)

    # All three candles green
    green1 = close_pd.shift(2) > open_pd.shift(2)
    green2 = close_pd.shift(1) > open_pd.shift(1)
    green3 = close_pd > open_pd

    # Each opens within previous body
    opens_in2 = (open_pd.shift(1) > np.minimum(open_pd.shift(2), close_pd.shift(2))) & (
        open_pd.shift(1) < np.maximum(open_pd.shift(2), close_pd.shift(2))
    )
    opens_in3 = (open_pd > np.minimum(open_pd.shift(1), close_pd.shift(1))) & (
        open_pd < np.maximum(open_pd.shift(1), close_pd.shift(1))
    )

    # Each closes higher
    close_higher2 = close_pd.shift(1) > close_pd.shift(2)
    close_higher3 = close_pd > close_pd.shift(1)

    soldiers = (
        green1 & green2 & green3 & opens_in2 & opens_in3 & close_higher2 & close_higher3
    )

    result = np.where(soldiers, 100, 0)
    result = Series(result, index=open_.index)

    result = to_cudf(result) if isinstance(open_, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = "CDL_3WHITESOLDIERS"
    result.category = "candles"
    return result


def cdl_three_black_crows(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Three Black Crows Pattern

    Strong bearish pattern: Three consecutive red candles, each opening
    within previous body and closing lower.

    Returns:
        -100 for three black crows, 0 otherwise
    """
    open_ = verify_series(open_, 3)
    high = verify_series(high, 3)
    low = verify_series(low, 3)
    close = verify_series(close, 3)
    offset = get_offset(offset)

    if any(x is None for x in [open_, high, low, close]):
        return None

    open_pd = to_pandas(open_)
    close_pd = to_pandas(close)

    # All three candles red
    red1 = close_pd.shift(2) < open_pd.shift(2)
    red2 = close_pd.shift(1) < open_pd.shift(1)
    red3 = close_pd < open_pd

    # Each opens within previous body
    opens_in2 = (open_pd.shift(1) > np.minimum(open_pd.shift(2), close_pd.shift(2))) & (
        open_pd.shift(1) < np.maximum(open_pd.shift(2), close_pd.shift(2))
    )
    opens_in3 = (open_pd > np.minimum(open_pd.shift(1), close_pd.shift(1))) & (
        open_pd < np.maximum(open_pd.shift(1), close_pd.shift(1))
    )

    # Each closes lower
    close_lower2 = close_pd.shift(1) < close_pd.shift(2)
    close_lower3 = close_pd < close_pd.shift(1)

    crows = red1 & red2 & red3 & opens_in2 & opens_in3 & close_lower2 & close_lower3

    result = np.where(crows, -100, 0)
    result = Series(result, index=open_.index)

    result = to_cudf(result) if isinstance(open_, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = "CDL_3BLACKCROWS"
    result.category = "candles"
    return result


def cdl_marubozu(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Marubozu Pattern

    Candle with no shadows (or very small shadows). Strong directional signal.
    Bullish: Green marubozu
    Bearish: Red marubozu

    Returns:
        100 for bullish marubozu, -100 for bearish marubozu, 0 otherwise
    """
    open_ = verify_series(open_, 1)
    high = verify_series(high, 1)
    low = verify_series(low, 1)
    close = verify_series(close, 1)
    offset = get_offset(offset)

    if any(x is None for x in [open_, high, low, close]):
        return None

    open_pd = to_pandas(open_)
    high_pd = to_pandas(high)
    low_pd = to_pandas(low)
    close_pd = to_pandas(close)

    body = abs(close_pd - open_pd)
    total_range = high_pd - low_pd

    # Very small shadows (< 5% of range)
    upper_shadow = high_pd - np.maximum(open_pd, close_pd)
    lower_shadow = np.minimum(open_pd, close_pd) - low_pd

    small_upper = upper_shadow < total_range * 0.05
    small_lower = lower_shadow < total_range * 0.05

    # Significant body (> 80% of range)
    significant_body = body > total_range * 0.8

    is_green = close_pd > open_pd
    is_red = close_pd < open_pd

    bullish = significant_body & small_upper & small_lower & is_green
    bearish = significant_body & small_upper & small_lower & is_red

    result = np.where(bullish, 100, np.where(bearish, -100, 0))
    result = Series(result, index=open_.index)

    result = to_cudf(result) if isinstance(open_, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = "CDL_MARUBOZU"
    result.category = "candles"
    return result


def cdl_spinning_top(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Spinning Top Pattern

    Small body with long upper and lower shadows. Indicates indecision.

    Returns:
        100 for spinning top, 0 otherwise
    """
    open_ = verify_series(open_, 1)
    high = verify_series(high, 1)
    low = verify_series(low, 1)
    close = verify_series(close, 1)
    offset = get_offset(offset)

    if any(x is None for x in [open_, high, low, close]):
        return None

    open_pd = to_pandas(open_)
    high_pd = to_pandas(high)
    low_pd = to_pandas(low)
    close_pd = to_pandas(close)

    body = abs(close_pd - open_pd)
    total_range = high_pd - low_pd
    upper_shadow = high_pd - np.maximum(open_pd, close_pd)
    lower_shadow = np.minimum(open_pd, close_pd) - low_pd

    # Small body (< 20% of range)
    small_body = body < total_range * 0.2

    # Both shadows significant (> 30% of range each)
    significant_upper = upper_shadow > total_range * 0.3
    significant_lower = lower_shadow > total_range * 0.3

    spinning_top = small_body & significant_upper & significant_lower

    result = np.where(spinning_top, 100, 0)
    result = Series(result, index=open_.index)

    result = to_cudf(result) if isinstance(open_, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = "CDL_SPINNINGTOP"
    result.category = "candles"
    return result


def cdl_long_line(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Long Line Candle

    Candle with a long body (significantly larger than average).

    Returns:
        100 for long green candle, -100 for long red candle, 0 otherwise
    """
    length = kwargs.get("length", 20)

    open_ = verify_series(open_, length)
    high = verify_series(high, length)
    low = verify_series(low, length)
    close = verify_series(close, length)
    offset = get_offset(offset)

    if any(x is None for x in [open_, high, low, close]):
        return None

    open_pd = to_pandas(open_)
    close_pd = to_pandas(close)

    body = abs(close_pd - open_pd)
    avg_body = body.rolling(window=length, min_periods=length).mean()

    # Body is significantly larger than average (> 1.5x)
    is_long = body > avg_body * 1.5

    is_green = close_pd > open_pd
    is_red = close_pd < open_pd

    bullish = is_long & is_green
    bearish = is_long & is_red

    result = np.where(bullish, 100, np.where(bearish, -100, 0))
    result = Series(result, index=open_.index)

    result = to_cudf(result) if isinstance(open_, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = "CDL_LONGLINE"
    result.category = "candles"
    return result


def cdl_inverted_hammer(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Inverted Hammer Pattern

    Similar to shooting star but at the bottom of a downtrend.
    Small body at bottom with long upper shadow.

    Returns:
        100 for inverted hammer, 0 otherwise
    """
    open_ = verify_series(open_, 2)
    high = verify_series(high, 2)
    low = verify_series(low, 2)
    close = verify_series(close, 2)
    offset = get_offset(offset)

    if any(x is None for x in [open_, high, low, close]):
        return None

    open_pd = to_pandas(open_)
    high_pd = to_pandas(high)
    low_pd = to_pandas(low)
    close_pd = to_pandas(close)

    body = abs(close_pd - open_pd)
    total_range = high_pd - low_pd
    upper_shadow = high_pd - np.maximum(open_pd, close_pd)
    lower_shadow = np.minimum(open_pd, close_pd) - low_pd

    # After a downtrend (previous candle red)
    prev_downtrend = close_pd.shift(1) < open_pd.shift(1)

    # Small body (< 30% of range)
    small_body = body < total_range * 0.3

    # Long upper shadow (> 2x body)
    long_upper = upper_shadow > body * 2

    # Small lower shadow (< 10% of range)
    small_lower = lower_shadow < total_range * 0.1

    inv_hammer = prev_downtrend & small_body & long_upper & small_lower

    result = np.where(inv_hammer, 100, 0)
    result = Series(result, index=open_.index)

    result = to_cudf(result) if isinstance(open_, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = "CDL_INVERTEDHAMMER"
    result.category = "candles"
    return result
