# -*- coding: utf-8 -*-
"""
Test suite for cudf-ta-lib
Tests all indicators for correctness and GPU acceleration
"""

import pytest
import numpy as np
import pandas as pd

# Try to import cuDF
try:
    import cudf

    CUDF_AVAILABLE = True
except ImportError:
    CUDF_AVAILABLE = False

import cudf_ta as ta


class TestOverlapIndicators:
    """Test overlap/moving average indicators"""

    @pytest.fixture
    def sample_data(self):
        """Generate sample OHLCV data"""
        np.random.seed(42)
        n = 100
        data = {
            "open": np.random.randn(n).cumsum() + 100,
            "high": np.random.randn(n).cumsum() + 102,
            "low": np.random.randn(n).cumsum() + 98,
            "close": np.random.randn(n).cumsum() + 100,
            "volume": np.random.randint(1000000, 10000000, n),
        }
        return pd.DataFrame(data)

    def test_sma(self, sample_data):
        """Test Simple Moving Average"""
        result = sample_data.ta.sma(length=20)
        assert result is not None
        assert len(result) == len(sample_data)
        assert result.name == "SMA_20"
        # First 19 values should be NaN
        assert result.iloc[:19].isna().all()
        # Remaining values should be valid
        assert not result.iloc[19:].isna().any()

    def test_ema(self, sample_data):
        """Test Exponential Moving Average"""
        result = sample_data.ta.ema(length=20)
        assert result is not None
        assert len(result) == len(sample_data)
        assert result.name == "EMA_20"
        # EMA should have fewer NaN values than SMA
        assert result.iloc[19:].notna().all()

    def test_dema(self, sample_data):
        """Test Double Exponential Moving Average"""
        result = sample_data.ta.dema(length=20)
        assert result is not None
        assert len(result) == len(sample_data)
        assert result.name == "DEMA_20"

    def test_tema(self, sample_data):
        """Test Triple Exponential Moving Average"""
        result = sample_data.ta.tema(length=20)
        assert result is not None
        assert len(result) == len(sample_data)
        assert result.name == "TEMA_20"


class TestMomentumIndicators:
    """Test momentum indicators"""

    @pytest.fixture
    def sample_data(self):
        """Generate sample OHLCV data"""
        np.random.seed(42)
        n = 100
        data = {
            "open": np.random.randn(n).cumsum() + 100,
            "high": np.random.randn(n).cumsum() + 102,
            "low": np.random.randn(n).cumsum() + 98,
            "close": np.random.randn(n).cumsum() + 100,
            "volume": np.random.randint(1000000, 10000000, n),
        }
        return pd.DataFrame(data)

    def test_rsi(self, sample_data):
        """Test Relative Strength Index"""
        result = sample_data.ta.rsi(length=14)
        assert result is not None
        assert len(result) == len(sample_data)
        assert result.name == "RSI_14"
        # RSI should be between 0 and 100
        valid_values = result.dropna()
        assert (valid_values >= 0).all() and (valid_values <= 100).all()

    def test_macd(self, sample_data):
        """Test MACD"""
        result = sample_data.ta.macd()
        assert result is not None
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) == 3  # MACD, MACDh, MACDs
        # Check column names contain expected substrings
        assert any("MACD" in col for col in result.columns)
        assert any("MACDh" in col for col in result.columns)
        assert any("MACDs" in col for col in result.columns)

    def test_stoch(self, sample_data):
        """Test Stochastic Oscillator"""
        result = sample_data.ta.stoch()
        assert result is not None
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) == 2  # STOCHk, STOCHd
        # Values should be between 0 and 100
        for col in result.columns:
            valid_values = result[col].dropna()
            assert (valid_values >= 0).all() and (valid_values <= 100).all()

    def test_willr(self, sample_data):
        """Test Williams %R"""
        result = sample_data.ta.willr(length=14)
        assert result is not None
        assert len(result) == len(sample_data)
        # Values should be between -100 and 0
        valid_values = result.dropna()
        assert (valid_values >= -100).all() and (valid_values <= 0).all()

    def test_cci(self, sample_data):
        """Test Commodity Channel Index"""
        result = sample_data.ta.cci(length=14)
        assert result is not None
        assert len(result) == len(sample_data)


class TestVolatilityIndicators:
    """Test volatility indicators"""

    @pytest.fixture
    def sample_data(self):
        """Generate sample OHLCV data"""
        np.random.seed(42)
        n = 100
        data = {
            "open": np.random.randn(n).cumsum() + 100,
            "high": np.random.randn(n).cumsum() + 102,
            "low": np.random.randn(n).cumsum() + 98,
            "close": np.random.randn(n).cumsum() + 100,
            "volume": np.random.randint(1000000, 10000000, n),
        }
        return pd.DataFrame(data)

    def test_atr(self, sample_data):
        """Test Average True Range"""
        result = sample_data.ta.atr(length=14)
        assert result is not None
        assert len(result) == len(sample_data)
        assert result.name == "ATR_14"
        # ATR should be positive
        valid_values = result.dropna()
        assert (valid_values >= 0).all()

    def test_natr(self, sample_data):
        """Test Normalized Average True Range"""
        result = sample_data.ta.natr(length=14)
        assert result is not None
        assert len(result) == len(sample_data)
        assert result.name == "NATR_14"

    def test_bbands(self, sample_data):
        """Test Bollinger Bands"""
        result = sample_data.ta.bbands(length=20, std=2.0)
        assert result is not None
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) == 5  # BBL, BBM, BBU, BBB, BBP
        # Upper band should be >= middle >= lower
        valid_idx = result.dropna().index
        assert (
            result.loc[valid_idx, result.columns[2]]
            >= result.loc[valid_idx, result.columns[1]]
        ).all()
        assert (
            result.loc[valid_idx, result.columns[1]]
            >= result.loc[valid_idx, result.columns[0]]
        ).all()

    def test_kc(self, sample_data):
        """Test Keltner Channels"""
        result = sample_data.ta.kc(length=20)
        assert result is not None
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) == 3  # KCLe, KCB, KCBe


class TestVolumeIndicators:
    """Test volume indicators"""

    @pytest.fixture
    def sample_data(self):
        """Generate sample OHLCV data"""
        np.random.seed(42)
        n = 100
        data = {
            "open": np.random.randn(n).cumsum() + 100,
            "high": np.random.randn(n).cumsum() + 102,
            "low": np.random.randn(n).cumsum() + 98,
            "close": np.random.randn(n).cumsum() + 100,
            "volume": np.random.randint(1000000, 10000000, n),
        }
        return pd.DataFrame(data)

    def test_obv(self, sample_data):
        """Test On Balance Volume"""
        result = sample_data.ta.obv()
        assert result is not None
        assert len(result) == len(sample_data)
        assert result.name == "OBV"

    def test_ad(self, sample_data):
        """Test Accumulation/Distribution Line"""
        result = sample_data.ta.ad()
        assert result is not None
        assert len(result) == len(sample_data)
        assert result.name == "AD"

    def test_adosc(self, sample_data):
        """Test Accumulation/Distribution Oscillator"""
        result = sample_data.ta.adosc()
        assert result is not None
        assert len(result) == len(sample_data)

    def test_cmf(self, sample_data):
        """Test Chaikin Money Flow"""
        result = sample_data.ta.cmf(length=20)
        assert result is not None
        assert len(result) == len(sample_data)

    def test_mfi(self, sample_data):
        """Test Money Flow Index"""
        result = sample_data.ta.mfi(length=14)
        assert result is not None
        assert len(result) == len(sample_data)
        # MFI should be between 0 and 100
        valid_values = result.dropna()
        assert (valid_values >= 0).all() and (valid_values <= 100).all()


class TestTrendIndicators:
    """Test trend indicators"""

    @pytest.fixture
    def sample_data(self):
        """Generate sample OHLCV data"""
        np.random.seed(42)
        n = 100
        data = {
            "open": np.random.randn(n).cumsum() + 100,
            "high": np.random.randn(n).cumsum() + 102,
            "low": np.random.randn(n).cumsum() + 98,
            "close": np.random.randn(n).cumsum() + 100,
            "volume": np.random.randint(1000000, 10000000, n),
        }
        return pd.DataFrame(data)

    def test_adx(self, sample_data):
        """Test Average Directional Movement Index"""
        result = sample_data.ta.adx(length=14)
        assert result is not None
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) == 3  # ADX, DMP, DMN

    def test_aroon(self, sample_data):
        """Test Aroon Oscillator"""
        result = sample_data.ta.aroon(length=14)
        assert result is not None
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) == 3  # AROONU, AROOND, AROONOSC

    def test_vortex(self, sample_data):
        """Test Vortex Indicator"""
        result = sample_data.ta.vortex(length=14)
        assert result is not None
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) == 2  # VIP, VIM


class TestStatisticsIndicators:
    """Test statistics indicators"""

    @pytest.fixture
    def sample_data(self):
        """Generate sample OHLCV data"""
        np.random.seed(42)
        n = 100
        data = {
            "open": np.random.randn(n).cumsum() + 100,
            "high": np.random.randn(n).cumsum() + 102,
            "low": np.random.randn(n).cumsum() + 98,
            "close": np.random.randn(n).cumsum() + 100,
            "volume": np.random.randint(1000000, 10000000, n),
        }
        return pd.DataFrame(data)

    def test_stdev(self, sample_data):
        """Test Standard Deviation"""
        result = sample_data.ta.stdev(length=30)
        assert result is not None
        assert len(result) == len(sample_data)
        # Standard deviation should be non-negative
        valid_values = result.dropna()
        assert (valid_values >= 0).all()

    def test_variance(self, sample_data):
        """Test Variance"""
        result = sample_data.ta.variance(length=30)
        assert result is not None
        assert len(result) == len(sample_data)
        # Variance should be non-negative
        valid_values = result.dropna()
        assert (valid_values >= 0).all()

    def test_zscore(self, sample_data):
        """Test Z-Score"""
        result = sample_data.ta.zscore(length=30)
        assert result is not None
        assert len(result) == len(sample_data)

    def test_skew(self, sample_data):
        """Test Skewness"""
        result = sample_data.ta.skew(length=30)
        assert result is not None
        assert len(result) == len(sample_data)

    def test_kurtosis(self, sample_data):
        """Test Kurtosis"""
        result = sample_data.ta.kurtosis(length=30)
        assert result is not None
        assert len(result) == len(sample_data)


class TestPerformanceIndicators:
    """Test performance indicators"""

    @pytest.fixture
    def sample_data(self):
        """Generate sample OHLCV data"""
        np.random.seed(42)
        n = 100
        data = {
            "open": np.random.randn(n).cumsum() + 100,
            "high": np.random.randn(n).cumsum() + 102,
            "low": np.random.randn(n).cumsum() + 98,
            "close": np.random.randn(n).cumsum() + 100,
            "volume": np.random.randint(1000000, 10000000, n),
        }
        return pd.DataFrame(data)

    def test_log_return(self, sample_data):
        """Test Log Return"""
        result = sample_data.ta.log_return()
        assert result is not None
        assert len(result) == len(sample_data)

    def test_percent_return(self, sample_data):
        """Test Percent Return"""
        result = sample_data.ta.percent_return()
        assert result is not None
        assert len(result) == len(sample_data)

    def test_drawdown(self, sample_data):
        """Test Drawdown"""
        result = sample_data.ta.drawdown()
        assert result is not None
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) == 2  # DD, MDD


class TestCandlestickPatterns:
    """Test candlestick pattern indicators"""

    @pytest.fixture
    def sample_data(self):
        """Generate sample OHLCV data"""
        np.random.seed(42)
        n = 100
        data = {
            "open": np.random.randn(n).cumsum() + 100,
            "high": np.random.randn(n).cumsum() + 102,
            "low": np.random.randn(n).cumsum() + 98,
            "close": np.random.randn(n).cumsum() + 100,
            "volume": np.random.randint(1000000, 10000000, n),
        }
        return pd.DataFrame(data)

    def test_ha(self, sample_data):
        """Test Heikin Ashi"""
        result = sample_data.ta.ha()
        assert result is not None
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) == 4  # HA_open, HA_high, HA_low, HA_close

    def test_cdl_doji(self, sample_data):
        """Test Doji Pattern"""
        result = sample_data.ta.cdl_doji()
        assert result is not None
        assert len(result) == len(sample_data)
        # Values should be 0 or 1
        valid_values = result.dropna()
        assert set(valid_values.unique()).issubset({0, 1})


@pytest.mark.skipif(not CUDF_AVAILABLE, reason="cuDF not available")
class TestGPUAcceleration:
    """Test GPU acceleration with cuDF"""

    @pytest.fixture
    def cudf_data(self):
        """Generate sample cuDF DataFrame"""
        np.random.seed(42)
        n = 10000
        data = {
            "open": np.random.randn(n).cumsum() + 100,
            "high": np.random.randn(n).cumsum() + 102,
            "low": np.random.randn(n).cumsum() + 98,
            "close": np.random.randn(n).cumsum() + 100,
            "volume": np.random.randint(1000000, 10000000, n),
        }
        pdf = pd.DataFrame(data)
        return cudf.from_pandas(pdf)

    def test_cudf_sma(self, cudf_data):
        """Test SMA with cuDF"""
        result = cudf_data.ta.sma(length=20)
        assert result is not None
        assert isinstance(result, cudf.Series)

    def test_cudf_rsi(self, cudf_data):
        """Test RSI with cuDF"""
        result = cudf_data.ta.rsi(length=14)
        assert result is not None
        assert isinstance(result, cudf.Series)

    def test_cudf_macd(self, cudf_data):
        """Test MACD with cuDF"""
        result = cudf_data.ta.macd()
        assert result is not None
        assert isinstance(result, cudf.DataFrame)

    def test_cudf_bbands(self, cudf_data):
        """Test Bollinger Bands with cuDF"""
        result = cudf_data.ta.bbands(length=20)
        assert result is not None
        assert isinstance(result, cudf.DataFrame)


class TestIndicatorValues:
    """Test that indicator values are reasonable"""

    @pytest.fixture
    def trending_data(self):
        """Generate trending data"""
        np.random.seed(42)
        n = 100
        # Create upward trending data
        trend = np.linspace(100, 150, n)
        noise = np.random.randn(n) * 2
        close = trend + noise

        data = {
            "open": close - 1,
            "high": close + 2,
            "low": close - 2,
            "close": close,
            "volume": np.random.randint(1000000, 10000000, n),
        }
        return pd.DataFrame(data)

    def test_rsi_in_uptrend(self, trending_data):
        """Test RSI in trending market"""
        result = trending_data.ta.rsi(length=14)
        # In an uptrend, RSI should generally be above 50
        valid_values = result.dropna()
        assert valid_values.mean() > 50

    def test_adx_in_trending_market(self, trending_data):
        """Test ADX in trending market"""
        result = trending_data.ta.adx(length=14)
        # ADX should be elevated in trending markets
        adx_values = result[f"ADX_14_14"].dropna()
        # Most ADX values should be above 20 (trending threshold)
        assert (adx_values > 20).mean() > 0.5

    def test_sma_follows_trend(self, trending_data):
        """Test SMA follows the trend"""
        result = trending_data.ta.sma(length=20)
        # SMA should also trend upward
        sma_values = result.dropna()
        assert sma_values.iloc[-1] > sma_values.iloc[0]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
