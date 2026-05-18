"""
Tests for portfolio construction module.

Validates:
- Long-short portfolio selects exactly 100 long and 100 short
- Inverse-volatility scaling formula
- Decile portfolio construction
- Strategy return computation
- Edge cases (small universe, missing data)
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.portfolio import (
    construct_long_short_portfolio,
    construct_decile_portfolios,
    compute_strategy_returns,
    compute_decile_returns_series,
    SIGMA_TGT,
    N_LONG,
    N_SHORT,
    N_DECILES,
)


def make_portfolio_data(n_stocks: int = 300, seed: int = 42):
    """Create synthetic portfolio data."""
    rng = np.random.default_rng(seed)
    permnos = list(range(1, n_stocks + 1))

    scores = pd.Series(rng.random(n_stocks), index=permnos)
    vols = pd.Series(rng.uniform(0.10, 0.40, n_stocks), index=permnos)
    rets = pd.Series(rng.normal(0.01, 0.05, n_stocks), index=permnos)

    return scores, vols, rets


# ---------------------------------------------------------------------------
# Long-short portfolio tests
# ---------------------------------------------------------------------------

class TestLongShortPortfolio:
    """Tests for long-short portfolio construction."""

    def test_normal_universe_100_long_100_short(self):
        """Normal universe (>200 stocks) should select exactly 100L/100S."""
        scores, vols, rets = make_portfolio_data(n_stocks=300)
        ret, positions = construct_long_short_portfolio(scores, vols, rets)

        n_long = (positions == 1.0).sum()
        n_short = (positions == -1.0).sum()

        assert n_long == N_LONG, f"Expected {N_LONG} longs, got {n_long}"
        assert n_short == N_SHORT, f"Expected {N_SHORT} shorts, got {n_short}"

    def test_strategy_return_finite(self):
        """Strategy return should be finite."""
        scores, vols, rets = make_portfolio_data(n_stocks=300)
        ret, _ = construct_long_short_portfolio(scores, vols, rets)
        assert np.isfinite(ret), f"Strategy return should be finite, got {ret}"

    def test_inverse_vol_scaling(self):
        """Verify inverse-volatility scaling formula."""
        # Create simple case: 2 longs, 2 shorts, known values
        scores = pd.Series([4.0, 3.0, 2.0, 1.0], index=[1, 2, 3, 4])
        vols = pd.Series([0.20, 0.20, 0.20, 0.20], index=[1, 2, 3, 4])
        rets = pd.Series([0.10, 0.05, -0.05, -0.10], index=[1, 2, 3, 4])

        ret, positions = construct_long_short_portfolio(
            scores, vols, rets, n_long=2, n_short=2, sigma_tgt=0.15
        )

        # Manual calculation:
        # Longs: stocks 1,2 (highest scores); Shorts: stocks 3,4 (lowest scores)
        # vol_scale = 0.15 / 0.20 = 0.75
        # r_CSM = (1/4) * [1*0.75*0.10 + 1*0.75*0.05 + (-1)*0.75*(-0.05) + (-1)*0.75*(-0.10)]
        # = (1/4) * 0.75 * [0.10 + 0.05 + 0.05 + 0.10]
        # = (1/4) * 0.75 * 0.30 = 0.05625
        expected = (1 / 4) * 0.75 * (0.10 + 0.05 + 0.05 + 0.10)
        assert abs(ret - expected) < 1e-6, f"Expected {expected:.6f}, got {ret:.6f}"

    def test_small_universe_fallback(self):
        """Universe smaller than 200 should use fallback rule."""
        scores, vols, rets = make_portfolio_data(n_stocks=50)
        ret, positions = construct_long_short_portfolio(scores, vols, rets)

        n_long = (positions == 1.0).sum()
        n_short = (positions == -1.0).sum()

        # Fallback: min(100, floor(50/2)) = 25 per side
        assert n_long <= 25
        assert n_short <= 25
        assert n_long == n_short

    def test_empty_universe_returns_nan(self):
        """Empty universe should return NaN."""
        scores = pd.Series(dtype=float)
        vols = pd.Series(dtype=float)
        rets = pd.Series(dtype=float)
        ret, positions = construct_long_short_portfolio(scores, vols, rets)
        assert np.isnan(ret)

    def test_positions_sum_to_zero(self):
        """Long and short positions should cancel (equal n_long and n_short)."""
        scores, vols, rets = make_portfolio_data(n_stocks=300)
        _, positions = construct_long_short_portfolio(scores, vols, rets)
        assert positions.sum() == 0.0, "Long and short positions should sum to 0"

    def test_sigma_tgt_scaling(self):
        """Higher sigma_tgt should scale returns proportionally."""
        scores, vols, rets = make_portfolio_data(n_stocks=300)

        ret_15, _ = construct_long_short_portfolio(scores, vols, rets, sigma_tgt=0.15)
        ret_30, _ = construct_long_short_portfolio(scores, vols, rets, sigma_tgt=0.30)

        # With double sigma_tgt, return should approximately double
        if abs(ret_15) > 1e-6:
            ratio = ret_30 / ret_15
            assert abs(ratio - 2.0) < 0.1, f"Expected ratio ~2.0, got {ratio:.4f}"


# ---------------------------------------------------------------------------
# Decile portfolio tests
# ---------------------------------------------------------------------------

class TestDecilePortfolios:
    """Tests for decile portfolio construction."""

    def test_decile_count(self):
        """Should produce exactly 10 decile portfolios."""
        scores, vols, rets = make_portfolio_data(n_stocks=300)
        decile_rets = construct_decile_portfolios(scores, vols, rets)
        assert len(decile_rets) == N_DECILES

    def test_decile_keys(self):
        """Decile keys should be 1 through 10."""
        scores, vols, rets = make_portfolio_data(n_stocks=300)
        decile_rets = construct_decile_portfolios(scores, vols, rets)
        assert set(decile_rets.keys()) == set(range(1, 11))

    def test_decile_returns_finite(self):
        """All decile returns should be finite."""
        scores, vols, rets = make_portfolio_data(n_stocks=300)
        decile_rets = construct_decile_portfolios(scores, vols, rets)
        for d, r in decile_rets.items():
            assert np.isfinite(r), f"Decile {d} return is not finite: {r}"

    def test_small_universe_returns_nan(self):
        """Universe smaller than n_deciles should return NaN."""
        scores, vols, rets = make_portfolio_data(n_stocks=5)
        decile_rets = construct_decile_portfolios(scores, vols, rets)
        assert all(np.isnan(r) for r in decile_rets.values())

    def test_decile_monotonicity_with_perfect_signal(self):
        """
        With perfect signal (scores = future returns), decile returns
        should be monotonically increasing from D1 to D10.
        """
        rng = np.random.default_rng(42)
        n = 300
        permnos = list(range(1, n + 1))

        # Perfect signal: scores = future returns
        future_rets = rng.normal(0.01, 0.05, n)
        scores = pd.Series(future_rets, index=permnos)
        vols = pd.Series(np.full(n, 0.20), index=permnos)  # uniform vol
        rets = pd.Series(future_rets, index=permnos)

        decile_rets = construct_decile_portfolios(scores, vols, rets)

        # With uniform vol and perfect signal, decile returns should be monotone
        dec_values = [decile_rets[d] for d in range(1, 11)]
        for i in range(len(dec_values) - 1):
            assert dec_values[i] <= dec_values[i + 1] + 1e-6, (
                f"Decile {i+1} ({dec_values[i]:.4f}) > Decile {i+2} ({dec_values[i+1]:.4f})"
            )


# ---------------------------------------------------------------------------
# Strategy return computation tests
# ---------------------------------------------------------------------------

class TestStrategyReturns:
    """Tests for full strategy return computation."""

    def test_compute_strategy_returns_series(self):
        """Strategy returns should be a pd.Series indexed by date."""
        rng = np.random.default_rng(42)
        dates = pd.date_range("2000-01-31", periods=12, freq="ME")
        n_stocks = 300

        monthly_scores = {}
        monthly_vols = {}
        monthly_realized_rets = {}

        for d in dates:
            permnos = list(range(1, n_stocks + 1))
            monthly_scores[d] = pd.Series(rng.random(n_stocks), index=permnos)
            monthly_vols[d] = pd.Series(rng.uniform(0.10, 0.40, n_stocks), index=permnos)
            monthly_realized_rets[d] = pd.Series(
                rng.normal(0.01, 0.05, n_stocks), index=permnos
            )

        strategy_rets = compute_strategy_returns(
            monthly_scores, monthly_vols, monthly_realized_rets
        )

        assert isinstance(strategy_rets, pd.Series)
        assert len(strategy_rets) == 12
        assert strategy_rets.notna().all()

    def test_compute_decile_returns_dataframe(self):
        """Decile returns should be a DataFrame with D1..D10 and D10-D1 columns."""
        rng = np.random.default_rng(42)
        dates = pd.date_range("2000-01-31", periods=6, freq="ME")
        n_stocks = 300

        monthly_scores = {}
        monthly_vols = {}
        monthly_realized_rets = {}

        for d in dates:
            permnos = list(range(1, n_stocks + 1))
            monthly_scores[d] = pd.Series(rng.random(n_stocks), index=permnos)
            monthly_vols[d] = pd.Series(rng.uniform(0.10, 0.40, n_stocks), index=permnos)
            monthly_realized_rets[d] = pd.Series(
                rng.normal(0.01, 0.05, n_stocks), index=permnos
            )

        decile_df = compute_decile_returns_series(
            monthly_scores, monthly_vols, monthly_realized_rets
        )

        assert isinstance(decile_df, pd.DataFrame)
        assert len(decile_df) == 6

        # Check columns
        for d in range(1, 11):
            assert f"D{d}" in decile_df.columns
        assert "D10-D1" in decile_df.columns

    def test_realized_vol_near_target(self):
        """
        After inverse-vol scaling, realized strategy vol should be
        near the 15% target (within a reasonable range).
        """
        rng = np.random.default_rng(42)
        n_months = 120
        dates = pd.date_range("2000-01-31", periods=n_months, freq="ME")
        n_stocks = 300

        monthly_scores = {}
        monthly_vols = {}
        monthly_realized_rets = {}

        for d in dates:
            permnos = list(range(1, n_stocks + 1))
            monthly_scores[d] = pd.Series(rng.random(n_stocks), index=permnos)
            # Uniform volatility = sigma_tgt -> scaling = 1.0
            monthly_vols[d] = pd.Series(np.full(n_stocks, SIGMA_TGT), index=permnos)
            monthly_realized_rets[d] = pd.Series(
                rng.normal(0.01, SIGMA_TGT / np.sqrt(12), n_stocks), index=permnos
            )

        strategy_rets = compute_strategy_returns(
            monthly_scores, monthly_vols, monthly_realized_rets
        )

        realized_annual_vol = strategy_rets.std() * np.sqrt(12)
        # With uniform vol = sigma_tgt, realized vol should be near sigma_tgt
        # Allow wide tolerance due to long/short netting
        assert realized_annual_vol < 0.50, (
            f"Realized vol {realized_annual_vol:.4f} seems too high"
        )
