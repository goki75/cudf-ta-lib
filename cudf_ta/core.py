# -*- coding: utf-8 -*-
"""
Core module for cudf-ta-lib
Provides the DataFrame accessor and main functionality
"""

from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import logging

import numpy as np

# Import available dataframe libraries
try:
    import cudf

    CUDF_AVAILABLE = True
except ImportError:
    CUDF_AVAILABLE = False

import pandas as pd
from pandas import DataFrame

from cudf_ta._meta import Category, Imports
from cudf_ta.utils import verify_series, is_cudf_dataframe, to_cudf, to_pandas

# Import all indicators
from cudf_ta.overlap import *
from cudf_ta.momentum import *
from cudf_ta.volatility import *
from cudf_ta.volume import *
from cudf_ta.trend import *
from cudf_ta.statistics import *
from cudf_ta.performance import *
from cudf_ta.candles import *
from cudf_ta.cycles import *

logger = logging.getLogger(__name__)


class CUDFTA:
    """
    Technical Analysis Indicators for cuDF/Pandas DataFrames

    This class provides GPU-accelerated technical indicators when using cuDF,
    with automatic fallback to pandas for indicators that require complex operations.

    Usage:
        import cudf
        import cudf_ta as ta

        df = cudf.read_csv('data.csv')

        # Access indicators via .ta accessor
        df.ta.sma(length=20)
        df.ta.rsi(length=14)
        df.ta.macd()
    """

    def __init__(self, df: DataFrame):
        self._df = df
        self._last_result = None
        self._last_run = None

    @property
    def adjusted(self) -> str:
        """Returns the name of the adjusted column if it exists."""
        # Check common adjusted close column names
        adj_cols = ["adj close", "adjusted", "adj_close", "adjusted_close"]
        for col in self._df.columns:
            if col.lower() in adj_cols:
                return col
        return "close"

    @property
    def last_run(self):
        """Returns the last run timestamp."""
        return self._last_run

    @property
    def last_result(self):
        """Returns the last computed result."""
        return self._last_result

    @property
    def categories(self) -> Dict[str, List[str]]:
        """Returns a dictionary of indicator categories."""
        return Category

    def _get_column(self, col_name: str) -> pd.Series:
        """Get a column by name, case-insensitive."""
        col_name_lower = col_name.lower()
        for col in self._df.columns:
            if col.lower() == col_name_lower:
                return self._df[col]
        raise ValueError(f"Column '{col_name}' not found in DataFrame")

    def _post_process(self, result, **kwargs) -> Any:
        """Post-process the result with fills and naming."""
        if result is None:
            return None

        self._last_result = result
        return result

    # Overlap Indicators
    def sma(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Simple Moving Average"""
        close = self._get_column("close")
        return sma(close, length=length, offset=offset, **kwargs)

    def ema(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Exponential Moving Average"""
        close = self._get_column("close")
        return ema(close, length=length, offset=offset, **kwargs)

    def wma(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Weighted Moving Average"""
        close = self._get_column("close")
        return wma(close, length=length, offset=offset, **kwargs)

    def dema(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Double Exponential Moving Average"""
        close = self._get_column("close")
        return dema(close, length=length, offset=offset, **kwargs)

    def tema(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Triple Exponential Moving Average"""
        close = self._get_column("close")
        return tema(close, length=length, offset=offset, **kwargs)

    # Momentum Indicators
    def rsi(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Relative Strength Index"""
        close = self._get_column("close")
        return rsi(close, length=length, offset=offset, **kwargs)

    def macd(
        self,
        fast: Optional[int] = None,
        slow: Optional[int] = None,
        signal: Optional[int] = None,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.DataFrame]:
        """Moving Average Convergence Divergence"""
        close = self._get_column("close")
        return macd(close, fast=fast, slow=slow, signal=signal, offset=offset, **kwargs)

    def stoch(
        self,
        k: Optional[int] = None,
        d: Optional[int] = None,
        smooth_k: Optional[int] = None,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.DataFrame]:
        """Stochastic Oscillator"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return stoch(
            high, low, close, k=k, d=d, smooth_k=smooth_k, offset=offset, **kwargs
        )

    def willr(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Williams %R"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return willr(high, low, close, length=length, offset=offset, **kwargs)

    def cci(
        self,
        length: Optional[int] = None,
        c: Optional[float] = None,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.Series]:
        """Commodity Channel Index"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return cci(high, low, close, length=length, c=c, offset=offset, **kwargs)

    # Volatility Indicators
    def atr(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Average True Range"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return atr(high, low, close, length=length, offset=offset, **kwargs)

    def natr(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Normalized Average True Range"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return natr(high, low, close, length=length, offset=offset, **kwargs)

    def bbands(
        self,
        length: Optional[int] = None,
        std: Optional[float] = None,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.DataFrame]:
        """Bollinger Bands"""
        close = self._get_column("close")
        return bbands(close, length=length, std=std, offset=offset, **kwargs)

    def kc(
        self,
        length: Optional[int] = None,
        scalar: Optional[float] = None,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.DataFrame]:
        """Keltner Channels"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return kc(
            high, low, close, length=length, scalar=scalar, offset=offset, **kwargs
        )

    # Volume Indicators
    def obv(self, offset: Optional[int] = None, **kwargs) -> Optional[pd.Series]:
        """On Balance Volume"""
        close = self._get_column("close")
        volume = self._get_column("volume")
        return obv(close, volume, offset=offset, **kwargs)

    def ad(self, offset: Optional[int] = None, **kwargs) -> Optional[pd.Series]:
        """Accumulation/Distribution Line"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        volume = self._get_column("volume")
        return ad(high, low, close, volume, offset=offset, **kwargs)

    def adosc(
        self,
        fast: Optional[int] = None,
        slow: Optional[int] = None,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.Series]:
        """Accumulation/Distribution Oscillator"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        volume = self._get_column("volume")
        return adosc(
            high, low, close, volume, fast=fast, slow=slow, offset=offset, **kwargs
        )

    def cmf(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Chaikin Money Flow"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        volume = self._get_column("volume")
        return cmf(high, low, close, volume, length=length, offset=offset, **kwargs)

    def mfi(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Money Flow Index"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        volume = self._get_column("volume")
        return mfi(high, low, close, volume, length=length, offset=offset, **kwargs)

    # Trend Indicators
    def adx(
        self,
        length: Optional[int] = None,
        lensig: Optional[int] = None,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.DataFrame]:
        """Average Directional Movement Index"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return adx(
            high, low, close, length=length, lensig=lensig, offset=offset, **kwargs
        )

    def aroon(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.DataFrame]:
        """Aroon Oscillator"""
        high = self._get_column("high")
        low = self._get_column("low")
        return aroon(high, low, length=length, offset=offset, **kwargs)

    def vortex(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.DataFrame]:
        """Vortex Indicator"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return vortex(high, low, close, length=length, offset=offset, **kwargs)

    # Statistics Indicators
    def stdev(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Standard Deviation"""
        close = self._get_column("close")
        return stdev(close, length=length, offset=offset, **kwargs)

    def variance(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Variance"""
        close = self._get_column("close")
        return variance(close, length=length, offset=offset, **kwargs)

    def zscore(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Z-Score"""
        close = self._get_column("close")
        return zscore(close, length=length, offset=offset, **kwargs)

    def skew(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Skewness"""
        close = self._get_column("close")
        return skew(close, length=length, offset=offset, **kwargs)

    def kurtosis(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Kurtosis"""
        close = self._get_column("close")
        return kurtosis(close, length=length, offset=offset, **kwargs)

    # Performance Indicators
    def log_return(
        self,
        length: Optional[int] = None,
        cumulative: bool = False,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.Series]:
        """Log Return"""
        close = self._get_column("close")
        return log_return(
            close, length=length, cumulative=cumulative, offset=offset, **kwargs
        )

    def percent_return(
        self,
        length: Optional[int] = None,
        cumulative: bool = False,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.Series]:
        """Percent Return"""
        close = self._get_column("close")
        return percent_return(
            close, length=length, cumulative=cumulative, offset=offset, **kwargs
        )

    def drawdown(
        self, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.DataFrame]:
        """Drawdown"""
        close = self._get_column("close")
        return drawdown(close, offset=offset, **kwargs)

    # Candlestick Patterns
    def ha(self, offset: Optional[int] = None, **kwargs) -> Optional[pd.DataFrame]:
        """Heikin Ashi"""
        open_ = self._get_column("open")
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return ha(open_, high, low, close, offset=offset, **kwargs)

    def cdl_doji(
        self, threshold: Optional[float] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Doji Pattern"""
        open_ = self._get_column("open")
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return cdl_doji(
            open_, high, low, close, threshold=threshold, offset=offset, **kwargs
        )

    # Cycle Indicators
    def dsp(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Ehlers Digital Signal Processing"""
        close = self._get_column("close")
        return dsp(close, length=length, offset=offset, **kwargs)

    def ebsw(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Ehlers Better Sine Wave"""
        close = self._get_column("close")
        return ebsw(close, length=length, offset=offset, **kwargs)


# Register the accessor with pandas DataFrame
@pd.api.extensions.register_dataframe_accessor("ta")
class CUDFTAAccessor(CUDFTA):
    """
    Pandas DataFrame Accessor for cudf-ta-lib

    This class extends CUDFTA and provides the .ta accessor for pandas DataFrames.
    When cuDF is available and the DataFrame is a cuDF DataFrame, operations are
    GPU-accelerated. Otherwise, they fall back to pandas.

    Usage:
        import pandas as pd
        import cudf_ta as ta

        df = pd.DataFrame({...})
        df.ta.sma(length=20)  # Returns SMA
    """

    # Overlap Indicators - Price Transforms
    def hl2(self, offset: Optional[int] = None, **kwargs) -> Optional[pd.Series]:
        """High-Low Average"""
        high = self._get_column("high")
        low = self._get_column("low")
        return hl2(high, low, offset=offset, **kwargs)

    def hlc3(self, offset: Optional[int] = None, **kwargs) -> Optional[pd.Series]:
        """High-Low-Close Average"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return hlc3(high, low, close, offset=offset, **kwargs)

    def ohlc4(self, offset: Optional[int] = None, **kwargs) -> Optional[pd.Series]:
        """Open-High-Low-Close Average"""
        open_ = self._get_column("open")
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return ohlc4(open_, high, low, close, offset=offset, **kwargs)

    # Overlap Indicators - Additional MAs
    def trima(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Triangular Moving Average"""
        close = self._get_column("close")
        return trima(close, length=length, offset=offset, **kwargs)

    def rma(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Wilder's Moving Average"""
        close = self._get_column("close")
        return rma(close, length=length, offset=offset, **kwargs)

    def vwma(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Volume Weighted Moving Average"""
        close = self._get_column("close")
        volume = self._get_column("volume")
        return vwma(close, volume, length=length, offset=offset, **kwargs)

    def t3(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """T3 Moving Average"""
        close = self._get_column("close")
        return t3(close, length=length, offset=offset, **kwargs)

    def zlma(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Zero Lag Moving Average"""
        close = self._get_column("close")
        return zlma(close, length=length, offset=offset, **kwargs)

    def kama(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Kaufman Adaptive Moving Average"""
        close = self._get_column("close")
        return kama(close, length=length, offset=offset, **kwargs)

    def hma(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Hull Moving Average"""
        close = self._get_column("close")
        return hma(close, length=length, offset=offset, **kwargs)

    def midpoint(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Midpoint"""
        high = self._get_column("high")
        low = self._get_column("low")
        return midpoint(high, low, length=length, offset=offset, **kwargs)

    # Momentum Indicators - Additional
    def ao(
        self,
        fast: Optional[int] = None,
        slow: Optional[int] = None,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.Series]:
        """Awesome Oscillator"""
        high = self._get_column("high")
        low = self._get_column("low")
        return ao(high, low, fast=fast, slow=slow, offset=offset, **kwargs)

    def apo(
        self,
        fast: Optional[int] = None,
        slow: Optional[int] = None,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.Series]:
        """Absolute Price Oscillator"""
        close = self._get_column("close")
        return apo(close, fast=fast, slow=slow, offset=offset, **kwargs)

    def bias(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Bias"""
        close = self._get_column("close")
        return bias(close, length=length, offset=offset, **kwargs)

    def bop(self, offset: Optional[int] = None, **kwargs) -> Optional[pd.Series]:
        """Balance of Power"""
        open_ = self._get_column("open")
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return bop(open_, high, low, close, offset=offset, **kwargs)

    def cmo(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Chande Momentum Oscillator"""
        close = self._get_column("close")
        return cmo(close, length=length, offset=offset, **kwargs)

    def roc(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Rate of Change"""
        close = self._get_column("close")
        return roc(close, length=length, offset=offset, **kwargs)

    def mom(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Momentum"""
        close = self._get_column("close")
        return mom(close, length=length, offset=offset, **kwargs)

    def ppo(
        self,
        fast: Optional[int] = None,
        slow: Optional[int] = None,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.Series]:
        """Percentage Price Oscillator"""
        close = self._get_column("close")
        return ppo(close, fast=fast, slow=slow, offset=offset, **kwargs)

    def trix(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """TRIX"""
        close = self._get_column("close")
        return trix(close, length=length, offset=offset, **kwargs)

    def tsi(
        self,
        fast: Optional[int] = None,
        slow: Optional[int] = None,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.Series]:
        """True Strength Index"""
        close = self._get_column("close")
        return tsi(close, fast=fast, slow=slow, offset=offset, **kwargs)

    def stochrsi(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.DataFrame]:
        """Stochastic RSI"""
        close = self._get_column("close")
        return stochrsi(close, length=length, offset=offset, **kwargs)

    def uo(
        self,
        fast: Optional[int] = None,
        medium: Optional[int] = None,
        slow: Optional[int] = None,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.Series]:
        """Ultimate Oscillator"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return uo(
            high,
            low,
            close,
            fast=fast,
            medium=medium,
            slow=slow,
            offset=offset,
            **kwargs,
        )

    def fisher(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Fisher Transform"""
        high = self._get_column("high")
        low = self._get_column("low")
        return fisher(high, low, length=length, offset=offset, **kwargs)

    def kst(self, offset: Optional[int] = None, **kwargs) -> Optional[pd.Series]:
        """Know Sure Thing"""
        close = self._get_column("close")
        return kst(close, offset=offset, **kwargs)

    # Volatility Indicators - Additional
    def true_range(self, offset: Optional[int] = None, **kwargs) -> Optional[pd.Series]:
        """True Range"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return true_range(high, low, close, offset=offset, **kwargs)

    def donchian(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.DataFrame]:
        """Donchian Channels"""
        high = self._get_column("high")
        low = self._get_column("low")
        return donchian(high, low, length=length, offset=offset, **kwargs)

    def aberration(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.DataFrame]:
        """Aberration"""
        close = self._get_column("close")
        return aberration(close, length=length, offset=offset, **kwargs)

    def accbands(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.DataFrame]:
        """Acceleration Bands"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return accbands(high, low, close, length=length, offset=offset, **kwargs)

    def massi(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Mass Index"""
        high = self._get_column("high")
        low = self._get_column("low")
        return massi(high, low, length=length, offset=offset, **kwargs)

    def rvi(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Relative Volatility Index"""
        close = self._get_column("close")
        return rvi(close, length=length, offset=offset, **kwargs)

    # Volume Indicators - Additional
    def eom(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Ease of Movement"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        volume = self._get_column("volume")
        return eom(high, low, close, volume, length=length, offset=offset, **kwargs)

    def kvo(
        self,
        fast: Optional[int] = None,
        slow: Optional[int] = None,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.Series]:
        """Klinger Volume Oscillator"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        volume = self._get_column("volume")
        return kvo(
            high, low, close, volume, fast=fast, slow=slow, offset=offset, **kwargs
        )

    def efi(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Elder's Force Index"""
        close = self._get_column("close")
        volume = self._get_column("volume")
        return efi(close, volume, length=length, offset=offset, **kwargs)

    def pvt(self, offset: Optional[int] = None, **kwargs) -> Optional[pd.Series]:
        """Price Volume Trend"""
        close = self._get_column("close")
        volume = self._get_column("volume")
        return pvt(close, volume, offset=offset, **kwargs)

    def vfi(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Volume Flow Indicator"""
        close = self._get_column("close")
        volume = self._get_column("volume")
        return vfi(close, volume, length=length, offset=offset, **kwargs)

    def nvi(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Negative Volume Index"""
        close = self._get_column("close")
        volume = self._get_column("volume")
        return nvi(close, volume, length=length, offset=offset, **kwargs)

    def pvi(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Positive Volume Index"""
        close = self._get_column("close")
        volume = self._get_column("volume")
        return pvi(close, volume, length=length, offset=offset, **kwargs)

    # Trend Indicators - Advanced (Pure Python)
    def psar(
        self,
        af0: Optional[float] = None,
        af: Optional[float] = None,
        max_af: Optional[float] = None,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.DataFrame]:
        """Parabolic Stop and Reverse"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return psar(
            high, low, close, af0=af0, af=af, max_af=max_af, offset=offset, **kwargs
        )

    def supertrend(
        self,
        length: Optional[int] = None,
        multiplier: Optional[float] = None,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.DataFrame]:
        """SuperTrend Indicator"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return supertrend(
            high,
            low,
            close,
            length=length,
            multiplier=multiplier,
            offset=offset,
            **kwargs,
        )

    def ichimoku(
        self,
        tenkan: Optional[int] = None,
        kijun: Optional[int] = None,
        senkou: Optional[int] = None,
        offset: Optional[int] = None,
        **kwargs,
    ) -> Optional[pd.DataFrame]:
        """Ichimoku Cloud"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return ichimoku(
            high,
            low,
            close,
            tenkan=tenkan,
            kijun=kijun,
            senkou=senkou,
            offset=offset,
            **kwargs,
        )

    def vwap(
        self, anchor: Optional[str] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Volume Weighted Average Price"""
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        volume = self._get_column("volume")
        return vwap(high, low, close, volume, anchor=anchor, offset=offset, **kwargs)

    # Statistics Indicators - Advanced (Pure Python)
    def linreg(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Linear Regression - Closing Price Projection"""
        close = self._get_column("close")
        return linreg_close(close, length=length, offset=offset, **kwargs)

    def linreg_angle(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Linear Regression Angle"""
        close = self._get_column("close")
        return linreg_angle(close, length=length, offset=offset, **kwargs)

    def linreg_intercept(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Linear Regression Intercept"""
        close = self._get_column("close")
        return linreg_intercept(close, length=length, offset=offset, **kwargs)

    def beta(
        self, length: Optional[int] = None, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Beta - Systematic Risk"""
        close = self._get_column("close")
        return beta(close, length=length, offset=offset, **kwargs)

    # Candlestick Patterns (Pure Python)
    def cdl_engulfing(
        self, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Engulfing Pattern"""
        open_ = self._get_column("open")
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return cdl_engulfing(open_, high, low, close, offset=offset, **kwargs)

    def cdl_hammer(self, offset: Optional[int] = None, **kwargs) -> Optional[pd.Series]:
        """Hammer Pattern"""
        open_ = self._get_column("open")
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return cdl_hammer(open_, high, low, close, offset=offset, **kwargs)

    def cdl_shooting_star(
        self, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Shooting Star Pattern"""
        open_ = self._get_column("open")
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return cdl_shooting_star(open_, high, low, close, offset=offset, **kwargs)

    def cdl_morning_star(
        self, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Morning Star Pattern"""
        open_ = self._get_column("open")
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return cdl_morning_star(open_, high, low, close, offset=offset, **kwargs)

    def cdl_evening_star(
        self, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Evening Star Pattern"""
        open_ = self._get_column("open")
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return cdl_evening_star(open_, high, low, close, offset=offset, **kwargs)

    def cdl_harami(self, offset: Optional[int] = None, **kwargs) -> Optional[pd.Series]:
        """Harami Pattern"""
        open_ = self._get_column("open")
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return cdl_harami(open_, high, low, close, offset=offset, **kwargs)

    def cdl_marubozu(
        self, offset: Optional[int] = None, **kwargs
    ) -> Optional[pd.Series]:
        """Marubozu Pattern"""
        open_ = self._get_column("open")
        high = self._get_column("high")
        low = self._get_column("low")
        close = self._get_column("close")
        return cdl_marubozu(open_, high, low, close, offset=offset, **kwargs)

    pass
