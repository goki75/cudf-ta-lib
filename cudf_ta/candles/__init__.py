# -*- coding: utf-8 -*-
"""Candlestick Patterns"""

# Original indicators
from cudf_ta.candles.core import ha, cdl_doji

# Pattern recognition (Pure Python)
from cudf_ta.candles.patterns import (
    cdl_engulfing,
    cdl_hammer,
    cdl_shooting_star,
    cdl_morning_star,
    cdl_evening_star,
    cdl_harami,
    cdl_piercing,
    cdl_dark_cloud_cover,
    cdl_three_white_soldiers,
    cdl_three_black_crows,
    cdl_marubozu,
    cdl_spinning_top,
    cdl_long_line,
    cdl_inverted_hammer,
)

__all__ = [
    "ha",
    "cdl_doji",
    "cdl_engulfing",
    "cdl_hammer",
    "cdl_shooting_star",
    "cdl_morning_star",
    "cdl_evening_star",
    "cdl_harami",
    "cdl_piercing",
    "cdl_dark_cloud_cover",
    "cdl_three_white_soldiers",
    "cdl_three_black_crows",
    "cdl_marubozu",
    "cdl_spinning_top",
    "cdl_long_line",
    "cdl_inverted_hammer",
]
