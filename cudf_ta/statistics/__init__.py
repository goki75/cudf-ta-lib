# -*- coding: utf-8 -*-
"""Statistics Indicators"""

# Original indicators (GPU-accelerated)
from cudf_ta.statistics.core import stdev, variance, zscore, skew, kurtosis

# Advanced indicators (Pure Python)
from cudf_ta.statistics.advanced import (
    linreg_close,
    linreg_angle,
    linreg_intercept,
    linreg_r2,
    correl,
    beta,
    tsf,
)

__all__ = [
    "stdev",
    "variance",
    "zscore",
    "skew",
    "kurtosis",
    "linreg_close",
    "linreg_angle",
    "linreg_intercept",
    "linreg_r2",
    "correl",
    "beta",
    "tsf",
]
