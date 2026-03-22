# -*- coding: utf-8 -*-
"""
cudf-ta-lib: GPU-Accelerated Technical Analysis Library

A GPU-accelerated technical analysis library using cuDF, with zero TA-Lib dependency.
"""

from cudf_ta._meta import (
    version,
    __version__,
    Category,
    CANDLE_AGG,
    EXCHANGE_TZ,
    RATE,
    Imports,
)

from cudf_ta.utils import (
    verify_series,
    get_offset,
    get_drift,
    is_cudf_dataframe,
    to_cudf,
    to_pandas,
)

# Import all categories
from cudf_ta.overlap import *
from cudf_ta.momentum import *
from cudf_ta.volatility import *
from cudf_ta.volume import *
from cudf_ta.trend import *
from cudf_ta.statistics import *
from cudf_ta.performance import *
from cudf_ta.candles import *
from cudf_ta.cycles import *

# Import core to register DataFrame accessor
import cudf_ta.core

__all__ = [
    "version",
    "__version__",
    "Category",
    "CANDLE_AGG",
    "EXCHANGE_TZ",
    "RATE",
    "Imports",
    "verify_series",
    "get_offset",
    "get_drift",
    "is_cudf_dataframe",
    "to_cudf",
    "to_pandas",
]
