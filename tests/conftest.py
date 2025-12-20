"""
Pytest configuration and shared fixtures.
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil


@pytest.fixture
def temp_data_dir():
    """Create a temporary directory for test data."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_countries_df():
    """Sample countries DataFrame for testing."""
    return pd.DataFrame({
        "country": ["United States", "Canada", "Germany"],
        "iso2": ["US", "CA", "DE"],
        "iso3": ["USA", "CAN", "DEU"],
        "continent": ["North America", "North America", "Europe"],
        "has_sea_access": [1, 1, 1],
        "currency": ["USD", "CAD", "EUR"],
    })


@pytest.fixture
def sample_trade_edges_df():
    """Sample trade edges DataFrame for testing."""
    return pd.DataFrame({
        "source": ["USA", "CAN", "DEU"],
        "target": ["CAN", "USA", "USA"],
        "TIME_PERIOD": [2022, 2022, 2022],
        "import_share_pct": [5.0, 3.0, 4.0],
        "export_share_pct": [4.0, 5.0, 3.0],
        "import_value_usd": [1000000.0, 800000.0, 900000.0],
        "export_value_usd": [950000.0, 850000.0, 920000.0],
        "trade_total": [1950000.0, 1650000.0, 1820000.0],
        "trade_balance": [-50000.0, 50000.0, 20000.0],
    })


@pytest.fixture
def sample_weekly_returns_df():
    """Sample weekly returns DataFrame for testing."""
    np.random.seed(42)
    weeks = 52
    return pd.DataFrame({
        "ticker": ["^GSPC", "^DJI", "^IXIC"] * 10,
        "country": ["United States"] * 30,
        "sector": ["Technology", "Finance", "Technology"] * 10,
        **{f"week_{i+1}": np.random.randn(30) * 0.02 for i in range(weeks)}
    })

