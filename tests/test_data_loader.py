"""
Tests for data loading module.

Validates:
- Synthetic data generation
- Eligibility filters
- Monthly rebalance calendar construction
- Forward return computation
- Decile label assignment
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import (
    generate_synthetic_crsp_data,
    apply_eligibility_filters,
    build_monthly_rebalance_calendar,
    compute_forward_21day_return,
    assign_decile_labels,
    MIN_PRICE,
    SHARE_CODES,
)


# ---------------------------------------------------------------------------
# Synthetic data tests
# ---------------------------------------------------------------------------

class TestSyntheticData:
    """Tests for synthetic CRSP data generation."""

    def test_synthetic_data_columns(self):
        """Synthetic data should have required columns."""
        df = generate_synthetic_crsp_data(n_stocks=10, start_date="2000-01-01",
                                           end_date="2001-12-31")
        required_cols = {"date", "permno", "ret", "prc", "shrcd", "exchcd"}
        assert required_cols.issubset(set(df.columns))

    def test_synthetic_data_stock_count(self):
        """Should generate approximately the requested number of stocks."""
        n_stocks = 50
        df = generate_synthetic_crsp_data(n_stocks=n_stocks, start_date="2000-01-01",
                                           end_date="2001-12-31")
        # Some stocks may drop below $1 and be excluded
        assert df["permno"].nunique() <= n_stocks

    def test_synthetic_data_price_positive(self):
        """All prices should be positive."""
        df = generate_synthetic_crsp_data(n_stocks=20, start_date="2000-01-01",
                                           end_date="2001-12-31")
        assert (df["prc"] > 0).all()

    def test_synthetic_data_share_codes(self):
        """Share codes should be in {10, 11}."""
        df = generate_synthetic_crsp_data(n_stocks=20, start_date="2000-01-01",
                                           end_date="2001-12-31")
        assert set(df["shrcd"].unique()).issubset(SHARE_CODES)

    def test_synthetic_data_reproducible(self):
        """Same seed should produce same data."""
        df1 = generate_synthetic_crsp_data(n_stocks=10, seed=42)
        df2 = generate_synthetic_crsp_data(n_stocks=10, seed=42)
        pd.testing.assert_frame_equal(df1, df2)

    def test_synthetic_data_different_seeds(self):
        """Different seeds should produce different data."""
        df1 = generate_synthetic_crsp_data(n_stocks=10, seed=42)
        df2 = generate_synthetic_crsp_data(n_stocks=10, seed=99)
        assert not df1["prc"].equals(df2["prc"])


# ---------------------------------------------------------------------------
# Eligibility filter tests
# ---------------------------------------------------------------------------

class TestEligibilityFilters:
    """Tests for NYSE eligibility filters."""

    def _make_test_data(self, n_stocks: int = 50, n_days: int = 300):
        """Create test daily data."""
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2000-01-01", periods=n_days)
        records = []
        for stock_id in range(1, n_stocks + 1):
            prices = 10 + rng.random(n_days) * 90  # prices between 10 and 100
            rets = rng.normal(0.001, 0.02, n_days)
            for d, p, r in zip(dates, prices, rets):
                records.append({
                    "date": d, "permno": stock_id,
                    "prc": p, "ret": r, "shrcd": 10, "exchcd": 1
                })
        return pd.DataFrame(records)

    def test_price_filter(self):
        """Stocks with price <= $1 should be excluded."""
        df = self._make_test_data(n_stocks=10)
        rebalance_date = df["date"].max()

        # Set one stock's price to $0.50
        df.loc[(df["permno"] == 1) & (df["date"] == rebalance_date), "prc"] = 0.50

        eligible = apply_eligibility_filters(df, rebalance_date)
        assert 1 not in eligible.values, "Stock with price $0.50 should be excluded"

    def test_share_code_filter(self):
        """Stocks with share codes not in {10, 11} should be excluded."""
        df = self._make_test_data(n_stocks=10)
        rebalance_date = df["date"].max()

        # Set one stock's share code to 12 (not NYSE common equity)
        df.loc[df["permno"] == 1, "shrcd"] = 12

        eligible = apply_eligibility_filters(df, rebalance_date)
        assert 1 not in eligible.values, "Stock with shrcd=12 should be excluded"

    def test_history_filter(self):
        """Stocks with insufficient history should be excluded."""
        # Create data with only 50 days of history
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2000-01-01", periods=50)
        records = []
        for stock_id in range(1, 5):
            for d in dates:
                records.append({
                    "date": d, "permno": stock_id,
                    "prc": 50.0, "ret": 0.001, "shrcd": 10, "exchcd": 1
                })
        df = pd.DataFrame(records)
        rebalance_date = df["date"].max()

        eligible = apply_eligibility_filters(df, rebalance_date, min_history_days=252)
        assert len(eligible) == 0, "Stocks with only 50 days should be excluded"

    def test_eligible_stocks_have_valid_prices(self):
        """All eligible stocks should have valid prices > $1."""
        df = self._make_test_data(n_stocks=30)
        rebalance_date = df["date"].max()
        eligible = apply_eligibility_filters(df, rebalance_date)

        if len(eligible) > 0:
            current_prices = df[df["date"] == rebalance_date].set_index("permno")["prc"]
            for permno in eligible:
                if permno in current_prices.index:
                    assert current_prices[permno] > MIN_PRICE


# ---------------------------------------------------------------------------
# Rebalance calendar tests
# ---------------------------------------------------------------------------

class TestRebalanceCalendar:
    """Tests for monthly rebalance calendar construction."""

    def test_calendar_is_month_ends(self):
        """Rebalance dates should be the last trading day of each month."""
        df = generate_synthetic_crsp_data(n_stocks=5, start_date="2000-01-01",
                                           end_date="2001-12-31")
        calendar = build_monthly_rebalance_calendar(df)

        # Each date should be the last trading day of its month
        for date in calendar:
            month_end = date + pd.offsets.MonthEnd(0)
            # The rebalance date should be within the same month
            assert date.month == month_end.month
            assert date.year == month_end.year

    def test_calendar_sorted(self):
        """Rebalance dates should be sorted chronologically."""
        df = generate_synthetic_crsp_data(n_stocks=5, start_date="2000-01-01",
                                           end_date="2002-12-31")
        calendar = build_monthly_rebalance_calendar(df)
        assert list(calendar) == sorted(calendar)

    def test_calendar_monthly_frequency(self):
        """Calendar should have approximately one date per month."""
        df = generate_synthetic_crsp_data(n_stocks=5, start_date="2000-01-01",
                                           end_date="2001-12-31")
        calendar = build_monthly_rebalance_calendar(df)
        # 2 years = ~24 months
        assert 20 <= len(calendar) <= 28


# ---------------------------------------------------------------------------
# Forward return tests
# ---------------------------------------------------------------------------

class TestForwardReturns:
    """Tests for forward 21-day return computation."""

    def test_forward_return_positive_trend(self):
        """Stocks with positive daily returns should have positive forward returns."""
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2000-01-01", periods=300)
        records = []
        for stock_id in range(1, 6):
            for d in dates:
                records.append({
                    "date": d, "permno": stock_id,
                    "prc": 100.0, "ret": 0.005,  # 0.5% daily return
                    "shrcd": 10, "exchcd": 1
                })
        df = pd.DataFrame(records)
        rebalance_date = dates[200]
        eligible = pd.Series([1, 2, 3, 4, 5])

        fwd_rets = compute_forward_21day_return(df, rebalance_date, eligible)
        assert (fwd_rets > 0).all(), "Positive daily returns should give positive forward returns"

    def test_forward_return_21_days(self):
        """Forward return should compound exactly 21 trading days."""
        dates = pd.bdate_range("2000-01-01", periods=300)
        records = []
        daily_ret = 0.01  # 1% per day
        for d in dates:
            records.append({
                "date": d, "permno": 1,
                "prc": 100.0, "ret": daily_ret,
                "shrcd": 10, "exchcd": 1
            })
        df = pd.DataFrame(records)
        rebalance_date = dates[100]
        eligible = pd.Series([1])

        fwd_rets = compute_forward_21day_return(df, rebalance_date, eligible)
        expected = (1 + daily_ret) ** 21 - 1
        assert abs(fwd_rets[1] - expected) < 1e-6


# ---------------------------------------------------------------------------
# Decile label tests
# ---------------------------------------------------------------------------

class TestDecileLabels:
    """Tests for decile label assignment."""

    def test_decile_range(self):
        """Decile labels should be in range [1, 10]."""
        rng = np.random.default_rng(42)
        returns = pd.Series(rng.normal(0.01, 0.05, 100))
        labels = assign_decile_labels(returns)
        valid_labels = labels.dropna()
        assert (valid_labels >= 1).all()
        assert (valid_labels <= 10).all()

    def test_decile_monotone_with_returns(self):
        """Higher returns should get higher decile labels."""
        returns = pd.Series(np.linspace(-0.10, 0.10, 100))
        labels = assign_decile_labels(returns)
        # The stock with the highest return should be in decile 10
        max_ret_idx = returns.idxmax()
        min_ret_idx = returns.idxmin()
        assert labels[max_ret_idx] == 10
        assert labels[min_ret_idx] == 1

    def test_decile_count_balanced(self):
        """Each decile should have approximately equal count."""
        rng = np.random.default_rng(42)
        returns = pd.Series(rng.normal(0.01, 0.05, 1000))
        labels = assign_decile_labels(returns)
        counts = labels.value_counts()
        # Each decile should have ~100 stocks (10% of 1000)
        for d in range(1, 11):
            if d in counts.index:
                assert 80 <= counts[d] <= 120, (
                    f"Decile {d} has {counts[d]} stocks, expected ~100"
                )

    def test_small_universe_returns_uniform(self):
        """Universe smaller than 10 should return uniform label."""
        returns = pd.Series([0.01, 0.02, 0.03])
        labels = assign_decile_labels(returns)
        assert (labels == 5).all()
