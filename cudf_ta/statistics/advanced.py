# -*- coding: utf-8 -*-
"""
Statistics Indicators - Advanced (Pure Python)
Linear Regression components and correlation functions
"""

from typing import Any, Optional
import numpy as np

try:
    from cudf import Series
except ImportError:
    from pandas import Series

from cudf_ta.utils import verify_series, get_offset, to_pandas, to_cudf


def linreg_close(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Linear Regression - Closing Price Projection

    Projects the closing price using linear regression.

    Args:
        close: Series of 'close' prices
        length: Period. Default: 14
        offset: How many periods to offset. Default: 0

    Returns:
        Series with projected close values
    """
    length = int(length) if length and length > 0 else 14
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    close_pd = to_pandas(close)

    def calc_projection(x):
        if len(x) < 2:
            return np.nan
        x_vals = np.arange(len(x))
        slope, intercept = np.polyfit(x_vals, x, 1)
        # Project to next value
        return intercept + slope * (len(x) - 1)

    result = close_pd.rolling(window=length, min_periods=length).apply(
        calc_projection, raw=True
    )

    result = to_cudf(result) if isinstance(close, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = f"LINREG_{length}"
    result.category = "statistics"
    return result


def linreg_angle(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Linear Regression Angle

    Returns the angle of the linear regression line in degrees.

    Args:
        close: Series of 'close' prices
        length: Period. Default: 14
        offset: How many periods to offset. Default: 0

    Returns:
        Series with angle values in degrees
    """
    length = int(length) if length and length > 0 else 14
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    close_pd = to_pandas(close)

    def calc_angle(x):
        if len(x) < 2:
            return np.nan
        x_vals = np.arange(len(x))
        slope, _ = np.polyfit(x_vals, x, 1)
        # Convert slope to degrees
        return np.degrees(np.arctan(slope))

    result = close_pd.rolling(window=length, min_periods=length).apply(
        calc_angle, raw=True
    )

    result = to_cudf(result) if isinstance(close, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = f"LINREG_ANGLE_{length}"
    result.category = "statistics"
    return result


def linreg_intercept(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Linear Regression Intercept

    Returns the intercept value of the linear regression line.

    Args:
        close: Series of 'close' prices
        length: Period. Default: 14
        offset: How many periods to offset. Default: 0

    Returns:
        Series with intercept values
    """
    length = int(length) if length and length > 0 else 14
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    close_pd = to_pandas(close)

    def calc_intercept(x):
        if len(x) < 2:
            return np.nan
        x_vals = np.arange(len(x))
        _, intercept = np.polyfit(x_vals, x, 1)
        return intercept

    result = close_pd.rolling(window=length, min_periods=length).apply(
        calc_intercept, raw=True
    )

    result = to_cudf(result) if isinstance(close, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = f"LINREG_INTERCEPT_{length}"
    result.category = "statistics"
    return result


def linreg_r2(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Linear Regression R-Squared

    Returns the R-squared value indicating how well the regression fits.

    Args:
        close: Series of 'close' prices
        length: Period. Default: 14
        offset: How many periods to offset. Default: 0

    Returns:
        Series with R-squared values (0-1)
    """
    length = int(length) if length and length > 0 else 14
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    close_pd = to_pandas(close)

    def calc_r2(x):
        if len(x) < 2:
            return np.nan
        x_vals = np.arange(len(x))
        slope, intercept = np.polyfit(x_vals, x, 1)
        y_pred = intercept + slope * x_vals
        ss_res = np.sum((x - y_pred) ** 2)
        ss_tot = np.sum((x - np.mean(x)) ** 2)
        return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

    result = close_pd.rolling(window=length, min_periods=length).apply(
        calc_r2, raw=True
    )

    result = to_cudf(result) if isinstance(close, Series) else result

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = f"LINREG_R2_{length}"
    result.category = "statistics"
    return result


def correl(
    x: Series,
    y: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Pearson's Correlation Coefficient

    Measures the linear correlation between two series.

    Args:
        x: First series
        y: Second series
        length: Rolling period. Default: 30
        offset: How many periods to offset. Default: 0

    Returns:
        Series with correlation values (-1 to 1)
    """
    length = int(length) if length and length > 0 else 30
    x = verify_series(x, length)
    y = verify_series(y, length)
    offset = get_offset(offset)

    if x is None or y is None:
        return None

    # Rolling correlation
    result = x.rolling(window=length, min_periods=length).corr(y)

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = f"CORREL_{length}"
    result.category = "statistics"
    return result


def beta(
    close: Series,
    market: Optional[Series] = None,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Beta - Systematic Risk

    Measures the volatility of a security relative to the overall market.

    Args:
        close: Series of 'close' prices
        market: Market index series (e.g., SPY). If None, uses first series
        length: Rolling period. Default: 30
        offset: How many periods to offset. Default: 0

    Returns:
        Series with beta values
    """
    length = int(length) if length and length > 0 else 30
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    if market is None:
        # If no market provided, calculate beta of close vs its own lag (autocorrelation)
        market = close.shift(length)

    # Calculate returns
    close_ret = close.pct_change()
    market_ret = market.pct_change()

    # Rolling covariance / rolling variance of market
    cov = close_ret.rolling(window=length, min_periods=length).cov(market_ret)
    market_var = market_ret.rolling(window=length, min_periods=length).var()

    result = cov / market_var.replace(0, np.nan)

    if offset != 0:
        result = result.shift(offset)
    if "fillna" in kwargs:
        result = result.fillna(kwargs["fillna"])

    result.name = f"BETA_{length}"
    result.category = "statistics"
    return result


def tsf(
    close: Series,
    length: Optional[int] = None,
    offset: Optional[int] = None,
    **kwargs: Any,
) -> Optional[Series]:
    """
    Time Series Forecast

    Projects the next value using linear regression.
    Alias for linreg_close.
    """
    return linreg_close(close, length=length, offset=offset, **kwargs)
