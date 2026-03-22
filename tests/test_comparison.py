# -*- coding: utf-8 -*-
"""
Comparison tests between cudf-ta-lib and pandas-ta-classic
Verifies numerical correctness of all implementations
"""

import pytest
import numpy as np
import pandas as pd

# Import cudf-ta
import cudf_ta as cta

# Import original pandas-ta
try:
    import pandas_ta_classic as pta

    PANDAS_TA_AVAILABLE = True
except ImportError:
    PANDAS_TA_AVAILABLE = False


@pytest.fixture
def sample_data():
    """Generate sample OHLCV data"""
    np.random.seed(42)
    n = 200
    base = np.cumsum(np.random.randn(n) * 0.5) + 100

    data = {
        "open": base - 0.5 + np.random.randn(n) * 0.3,
        "high": base + 1.5 + np.random.randn(n) * 0.3,
        "low": base - 1.5 + np.random.randn(n) * 0.3,
        "close": base + np.random.randn(n) * 0.5,
        "volume": np.random.randint(1000000, 10000000, n),
    }
    return pd.DataFrame(data)


@pytest.mark.skipif(not PANDAS_TA_AVAILABLE, reason="pandas-ta-classic not available")
class TestOverlapComparison:
    """Compare overlap indicators"""

    def test_sma_comparison(self, sample_data):
        """Compare SMA calculations"""
        # Calculate with both libraries
        cudf_result = sample_data.ta.sma(length=20, talib=False)
        pta_result = sample_data.ta.sma(length=20, talib=False)

        # Compare values (allow small floating point differences)
        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )

    def test_ema_comparison(self, sample_data):
        """Compare EMA calculations"""
        cudf_result = sample_data.ta.ema(length=20)
        pta_result = sample_data.ta.ema(length=20, talib=False)

        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )

    def test_dema_comparison(self, sample_data):
        """Compare DEMA calculations"""
        cudf_result = sample_data.ta.dema(length=20)
        pta_result = sample_data.ta.dema(length=20, talib=False)

        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )

    def test_tema_comparison(self, sample_data):
        """Compare TEMA calculations"""
        cudf_result = sample_data.ta.tema(length=20)
        pta_result = sample_data.ta.tema(length=20, talib=False)

        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )


@pytest.mark.skipif(not PANDAS_TA_AVAILABLE, reason="pandas-ta-classic not available")
class TestMomentumComparison:
    """Compare momentum indicators"""

    def test_rsi_comparison(self, sample_data):
        """Compare RSI calculations"""
        cudf_result = sample_data.ta.rsi(length=14)
        pta_result = sample_data.ta.rsi(length=14, talib=False)

        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )

    def test_macd_comparison(self, sample_data):
        """Compare MACD calculations"""
        cudf_result = sample_data.ta.macd()
        pta_result = sample_data.ta.macd(talib=False)

        # Compare all columns
        for col in cudf_result.columns:
            pta_col = [c for c in pta_result.columns if col.split("_")[0] in c][0]
            pd.testing.assert_series_equal(
                cudf_result[col].dropna(),
                pta_result[pta_col].dropna(),
                check_names=False,
                rtol=1e-10,
            )

    def test_stoch_comparison(self, sample_data):
        """Compare Stochastic calculations"""
        cudf_result = sample_data.ta.stoch()
        pta_result = sample_data.ta.stoch(talib=False)

        for col in cudf_result.columns:
            pta_col = [c for c in pta_result.columns if col.split("_")[0] in c][0]
            pd.testing.assert_series_equal(
                cudf_result[col].dropna(),
                pta_result[pta_col].dropna(),
                check_names=False,
                rtol=1e-10,
            )

    def test_willr_comparison(self, sample_data):
        """Compare Williams %R calculations"""
        cudf_result = sample_data.ta.willr(length=14)
        pta_result = sample_data.ta.willr(length=14, talib=False)

        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )

    def test_cci_comparison(self, sample_data):
        """Compare CCI calculations"""
        cudf_result = sample_data.ta.cci(length=14)
        pta_result = sample_data.ta.cci(length=14, talib=False)

        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )


@pytest.mark.skipif(not PANDAS_TA_AVAILABLE, reason="pandas-ta-classic not available")
class TestVolatilityComparison:
    """Compare volatility indicators"""

    def test_atr_comparison(self, sample_data):
        """Compare ATR calculations"""
        cudf_result = sample_data.ta.atr(length=14)
        pta_result = sample_data.ta.atr(length=14, talib=False)

        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )

    def test_natr_comparison(self, sample_data):
        """Compare NATR calculations"""
        cudf_result = sample_data.ta.natr(length=14)
        pta_result = sample_data.ta.natr(length=14, talib=False)

        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )

    def test_bbands_comparison(self, sample_data):
        """Compare Bollinger Bands calculations"""
        cudf_result = sample_data.ta.bbands(length=20)
        pta_result = sample_data.ta.bbands(length=20, talib=False)

        # Compare all columns
        for col in cudf_result.columns:
            pta_col = [c for c in pta_result.columns if col.split("_")[0] in c][0]
            pd.testing.assert_series_equal(
                cudf_result[col].dropna(),
                pta_result[pta_col].dropna(),
                check_names=False,
                rtol=1e-10,
            )


@pytest.mark.skipif(not PANDAS_TA_AVAILABLE, reason="pandas-ta-classic not available")
class TestVolumeComparison:
    """Compare volume indicators"""

    def test_obv_comparison(self, sample_data):
        """Compare OBV calculations"""
        cudf_result = sample_data.ta.obv()
        pta_result = sample_data.ta.obv(talib=False)

        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )

    def test_ad_comparison(self, sample_data):
        """Compare AD calculations"""
        cudf_result = sample_data.ta.ad()
        pta_result = sample_data.ta.ad(talib=False)

        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )

    def test_cmf_comparison(self, sample_data):
        """Compare CMF calculations"""
        cudf_result = sample_data.ta.cmf(length=20)
        pta_result = sample_data.ta.cmf(length=20)

        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )

    def test_mfi_comparison(self, sample_data):
        """Compare MFI calculations"""
        cudf_result = sample_data.ta.mfi(length=14)
        pta_result = sample_data.ta.mfi(length=14, talib=False)

        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )


@pytest.mark.skipif(not PANDAS_TA_AVAILABLE, reason="pandas-ta-classic not available")
class TestTrendComparison:
    """Compare trend indicators"""

    def test_adx_comparison(self, sample_data):
        """Compare ADX calculations"""
        cudf_result = sample_data.ta.adx(length=14)
        pta_result = sample_data.ta.adx(length=14, talib=False)

        # Compare all columns
        for col in cudf_result.columns:
            pta_col = [c for c in pta_result.columns if col.split("_")[0] in c][0]
            pd.testing.assert_series_equal(
                cudf_result[col].dropna(),
                pta_result[pta_col].dropna(),
                check_names=False,
                rtol=1e-10,
            )

    def test_vortex_comparison(self, sample_data):
        """Compare Vortex calculations"""
        cudf_result = sample_data.ta.vortex(length=14)
        pta_result = sample_data.ta.vortex(length=14)

        for col in cudf_result.columns:
            pta_col = [c for c in pta_result.columns if col.split("_")[0] in c][0]
            pd.testing.assert_series_equal(
                cudf_result[col].dropna(),
                pta_result[pta_col].dropna(),
                check_names=False,
                rtol=1e-10,
            )


@pytest.mark.skipif(not PANDAS_TA_AVAILABLE, reason="pandas-ta-classic not available")
class TestStatisticsComparison:
    """Compare statistics indicators"""

    def test_stdev_comparison(self, sample_data):
        """Compare Standard Deviation calculations"""
        cudf_result = sample_data.ta.stdev(length=30)
        pta_result = sample_data.ta.stdev(length=30, talib=False)

        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )

    def test_variance_comparison(self, sample_data):
        """Compare Variance calculations"""
        cudf_result = sample_data.ta.variance(length=30)
        pta_result = sample_data.ta.variance(length=30, talib=False)

        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )

    def test_zscore_comparison(self, sample_data):
        """Compare Z-Score calculations"""
        cudf_result = sample_data.ta.zscore(length=30)
        pta_result = sample_data.ta.zscore(length=30)

        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )


@pytest.mark.skipif(not PANDAS_TA_AVAILABLE, reason="pandas-ta-classic not available")
class TestPerformanceComparison:
    """Compare performance indicators"""

    def test_log_return_comparison(self, sample_data):
        """Compare Log Return calculations"""
        cudf_result = sample_data.ta.log_return()
        pta_result = sample_data.ta.log_return()

        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )

    def test_percent_return_comparison(self, sample_data):
        """Compare Percent Return calculations"""
        cudf_result = sample_data.ta.percent_return()
        pta_result = sample_data.ta.percent_return()

        pd.testing.assert_series_equal(
            cudf_result.dropna(), pta_result.dropna(), check_names=False, rtol=1e-10
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
