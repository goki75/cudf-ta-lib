# -*- coding: utf-8 -*-
"""
Meta information for cudf-ta-lib
Contains Category definitions, version information, and import checks.
"""

from importlib.util import find_spec
from pathlib import Path
from typing import Dict, List, Optional, Union

# Version information - dynamically determined from git tags via setuptools_scm
try:
    from cudf_ta._version import version as __version__
except ImportError:
    __version__ = "0.0.0"

version = __version__

# Import availability checks
Imports = {
    "cudf": find_spec("cudf") is not None,
    "numba": find_spec("numba") is not None,
    "scipy": find_spec("scipy") is not None,
}


def _build_category_dict() -> Dict[str, List[str]]:
    """
    Dynamically build the Category dictionary by scanning the package directory structure.
    """
    categories = {}
    package_dir = Path(__file__).parent

    valid_categories = {
        "candles",
        "cycles",
        "momentum",
        "overlap",
        "performance",
        "statistics",
        "trend",
        "volatility",
        "volume",
    }

    for category_path in package_dir.iterdir():
        if not category_path.is_dir():
            continue

        category_name = category_path.name

        if category_name.startswith("_") or category_name.startswith("."):
            continue
        if category_name == "__pycache__":
            continue
        if category_name not in valid_categories:
            continue

        indicators = []
        for file_path in category_path.glob("*.py"):
            if file_path.name != "__init__.py":
                indicators.append(file_path.stem)

        if indicators:
            categories[category_name] = sorted(indicators)

    return categories


# Dynamically build the Category dictionary
Category = _build_category_dict()

# Candle aggregation dictionary
CANDLE_AGG = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
}

# Exchange timezone offsets
EXCHANGE_TZ = {
    "NZSX": 12,
    "ASX": 11,
    "TSE": 9,
    "HKE": 8,
    "SSE": 8,
    "SGX": 8,
    "NSE": 5.5,
    "DIFX": 4,
    "RTS": 3,
    "JSE": 2,
    "FWB": 1,
    "LSE": 1,
    "BMF": -2,
    "NYSE": -4,
    "TSX": -4,
}

# Rate constants
RATE = {
    "DAYS_PER_MONTH": 21,
    "MINUTES_PER_HOUR": 60,
    "MONTHS_PER_YEAR": 12,
    "QUARTERS_PER_YEAR": 4,
    "TRADING_DAYS_PER_YEAR": 252,
    "TRADING_HOURS_PER_DAY": 6.5,
    "WEEKS_PER_YEAR": 52,
    "YEARLY": 1,
}
