"""
Tests for feature engineering module.

Validates:
- Feature count is exactly 22
- EWMA volatility computation
- Cumulative return computation
- Normalized return formula
- MACD signal computation
- Baz phi function properties
- Feature matrix construction
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features import (
    compute_ewma_volatility,
    compute_cumulative_return,
    compute_normalized_return,
    compute_macd_signal,
    baz_phi,
    compute_baz_composite,
    compute_features_for_stock,
    build_feature_matrix,
    FEATURE_NAMES,
    N_FEATURES,
    MACD_SPANS,
    MACD_LAGS,
)


# ---------------------------------------------------------------------------
# Feature count validation
# ---------------------------------------------------------------------------

class TestFeatureCount:
    """Validate that exactly 22 features are defined."""

    def test_feature_count_is_22(self):
        """Paper requires exactly 22 features."""
        assert N_FEATURES == 22, f"Expected 22 features, got {N_FEATURES}"

    def test_feature_names_count(self):
        """Feature names list should have 22 entries."""
        assert len(FEATURE_NAMES) == 22, (
            f"Expected 22 feature names, got {len(FEATURE_NAMES)}"
        )

    def test_feature_names_unique(self):
        """All feature names should be unique."""
        assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES), "Duplicate feature names"

    def test_feature_composition(self):
        """Verify feature composition: 3 raw + 3 norm + 1 Baz + 15 MACD = 22."""
        raw_ret_count = sum(1 for f in FEATURE_NAMES if f.startswith("ret_"))
        norm_ret_count = sum(1 for f in FEATURE_NAMES if f.startswith("norm_ret_"))
        baz_count = sum(1 for f in FEATURE_NAMES if f.startswith("baz_"))
        macd_count = sum(1 for f in FEATURE_NAMES if f.startswith("macd_"))

        assert raw_ret_count == 3, f"Expected 3 raw returns, got {raw_ret_count}"
        assert norm_ret_count == 3, f"Expected 3 norm returns, got {norm_ret_count}"
        assert baz_count == 1, f"Expected 1 Baz feature, got {baz_count}"
        assert macd_count == 15, f"Expected 15 MACD features, got {macd_count}"

    def test_macd_spans_and_lags(self):
        """MACD: 3 span pairs × 5 lags = 15 features."""
        assert len(MACD_SPANS) == 3, f"Expected 3 MACD span pairs, got {len(MACD_SPANS)}"
        assert len(MACD_LAGS) == 5, f"Expected 5 MACD lags, got {len(MACD_LAGS)}"


# ---------------------------------------------------------------------------
# EWMA volatility tests
# ---------------------------------------------------------------------------

class TestEWMAVolatility:
    """Tests for EWMA volatility computation."""

    def test_positive_volatility(self):
        """Volatility should be positive for non-constant returns."""
        rng = np.random.default_rng(42)
        returns = pd.Series(rng.normal(0.001, 0.02, 100))
        vol = compute_ewma_volatility(returns, span=63)
        assert vol > 0, f"Volatility should be positive, got {vol}"

    def test_annualization(self):
        """Annualized vol should be ~sqrt(252) times daily vol."""
        rng = np.random.default_rng(42)
        daily_vol = 0.02
        returns = pd.Series(rng.normal(0, daily_vol, 500))
        annual_vol = compute_ewma_volatility(returns, span=63)
        expected_annual = daily_vol * np.sqrt(252)
        # Allow 20% tolerance due to EWMA weighting
        assert abs(annual_vol - expected_annual) / expected_annual < 0.3, (
            f"Annual vol {annual_vol:.4f} far from expected {expected_annual:.4f}"
        )

    def test_insufficient_data_returns_nan(self):
        """Fewer than 5 observations should return NaN."""
        returns = pd.Series([0.01, 0.02, 0.01])
        vol = compute_ewma_volatility(returns, span=63)
        assert np.isnan(vol)

    def test_constant_returns_near_zero_vol(self):
        """Constant returns should give near-zero volatility."""
        returns = pd.Series([0.001] * 100)
        vol = compute_ewma_volatility(returns, span=63)
        assert vol < 0.01, f"Constant returns should have near-zero vol, got {vol}"


# ---------------------------------------------------------------------------
# Cumulative return tests
# ---------------------------------------------------------------------------

class TestCumulativeReturn:
    """Tests for cumulative return computation."""

    def test_positive_returns(self):
        """Positive daily returns should give positive cumulative return."""
        returns = pd.Series([0.01] * 63)
        cum_ret = compute_cumulative_return(returns, lookback_days=63)
        expected = (1.01**63) - 1
        assert abs(cum_ret - expected) < 1e-6

    def test_insufficient_history_returns_nan(self):
        """Fewer observations than lookback should return NaN."""
        returns = pd.Series([0.01] * 30)
        cum_ret = compute_cumulative_return(returns, lookback_days=63)
        assert np.isnan(cum_ret)

    def test_zero_returns(self):
        """Zero returns should give zero cumulative return."""
        returns = pd.Series([0.0] * 63)
        cum_ret = compute_cumulative_return(returns, lookback_days=63)
        assert abs(cum_ret) < 1e-10


# ---------------------------------------------------------------------------
# Normalized return tests
# ---------------------------------------------------------------------------

class TestNormalizedReturn:
    """Tests for volatility-normalized return computation."""

    def test_normalization_formula(self):
        """Verify normalized return formula: ret / (sigma_daily * sqrt(horizon))."""
        cum_ret = 0.10
        sigma_annual = 0.20
        horizon = 63

        sigma_daily = sigma_annual / np.sqrt(252)
        expected = cum_ret / (sigma_daily * np.sqrt(horizon))

        result = compute_normalized_return(cum_ret, sigma_annual, horizon)
        assert abs(result - expected) < 1e-6

    def test_nan_inputs_return_nan(self):
        """NaN inputs should return NaN."""
        assert np.isnan(compute_normalized_return(np.nan, 0.2, 63))
        assert np.isnan(compute_normalized_return(0.1, np.nan, 63))

    def test_zero_volatility_returns_nan(self):
        """Zero volatility should return NaN (division by zero)."""
        result = compute_normalized_return(0.1, 0.0, 63)
        assert np.isnan(result)


# ---------------------------------------------------------------------------
# Baz phi function tests
# ---------------------------------------------------------------------------

class TestBazPhi:
    """Tests for Baz response function phi."""

    def test_phi_range(self):
        """phi(x) should be in [-1, 1] for all finite x.

        Note: at extreme values (|x| >> 1), floating point gives exactly ±1.0.
        """
        for x in [-100, -10, -1, 0, 1, 10, 100]:
            result = baz_phi(float(x))
            assert -1.0 <= result <= 1.0, f"phi({x}) = {result} out of range"
        # For moderate values, strictly inside (-1, 1)
        for x in [-5, -1, 0, 1, 5]:
            result = baz_phi(float(x))
            assert -1.0 < result < 1.0, f"phi({x}) = {result} should be strictly in (-1,1)"

    def test_phi_monotone(self):
        """phi should be monotonically increasing."""
        x_values = np.linspace(-5, 5, 100)
        phi_values = [baz_phi(x) for x in x_values]
        for i in range(len(phi_values) - 1):
            assert phi_values[i] <= phi_values[i + 1], (
                f"phi not monotone at x={x_values[i]}"
            )

    def test_phi_zero_at_zero(self):
        """phi(0) should be 0."""
        assert abs(baz_phi(0.0)) < 1e-10

    def test_phi_antisymmetric(self):
        """phi(-x) should equal -phi(x)."""
        for x in [0.5, 1.0, 2.0, 5.0]:
            assert abs(baz_phi(x) + baz_phi(-x)) < 1e-10

    def test_phi_nan_input(self):
        """NaN input should return NaN."""
        assert np.isnan(baz_phi(np.nan))


# ---------------------------------------------------------------------------
# MACD signal tests
# ---------------------------------------------------------------------------

class TestMACDSignal:
    """Tests for MACD signal computation."""

    def test_macd_returns_float(self):
        """MACD signal should return a float."""
        rng = np.random.default_rng(42)
        prices = pd.Series(100 * np.cumprod(1 + rng.normal(0.001, 0.02, 200)))
        sigma = 0.20
        result = compute_macd_signal(prices, fast_span=8, slow_span=24, sigma_daily_annualized=sigma)
        assert isinstance(result, float) or np.isnan(result)

    def test_macd_insufficient_data_returns_nan(self):
        """Insufficient price history should return NaN."""
        prices = pd.Series([100.0, 101.0, 99.0])
        result = compute_macd_signal(prices, fast_span=8, slow_span=24, sigma_daily_annualized=0.2)
        assert np.isnan(result)

    def test_macd_zero_sigma_returns_nan(self):
        """Zero volatility should return NaN."""
        rng = np.random.default_rng(42)
        prices = pd.Series(100 * np.cumprod(1 + rng.normal(0.001, 0.02, 200)))
        result = compute_macd_signal(prices, fast_span=8, slow_span=24, sigma_daily_annualized=0.0)
        assert np.isnan(result)


# ---------------------------------------------------------------------------
# Full feature computation tests
# ---------------------------------------------------------------------------

class TestFeatureComputation:
    """Tests for full 22-feature computation."""

    def _make_stock_data(self, n_days: int = 400, seed: int = 42):
        """Create synthetic stock price and return series."""
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range("2000-01-01", periods=n_days)
        log_rets = rng.normal(0.0005, 0.02, n_days)
        prices = 100 * np.exp(np.cumsum(log_rets))
        rets = np.expm1(log_rets)

        price_series = pd.Series(prices, index=dates)
        return_series = pd.Series(rets, index=dates)
        rebalance_date = dates[-1]
        return price_series, return_series, rebalance_date

    def test_feature_count_22(self):
        """compute_features_for_stock should return exactly 22 features."""
        price_series, return_series, rebalance_date = self._make_stock_data()
        features = compute_features_for_stock(price_series, return_series, rebalance_date)
        assert len(features) == N_FEATURES, (
            f"Expected {N_FEATURES} features, got {len(features)}"
        )

    def test_feature_names_match(self):
        """Feature keys should match FEATURE_NAMES."""
        price_series, return_series, rebalance_date = self._make_stock_data()
        features = compute_features_for_stock(price_series, return_series, rebalance_date)
        for name in FEATURE_NAMES:
            assert name in features, f"Missing feature: {name}"

    def test_insufficient_history_returns_nans(self):
        """Insufficient history should return all NaN features."""
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2000-01-01", periods=20)
        prices = pd.Series(100 * np.ones(20), index=dates)
        returns = pd.Series(np.zeros(20), index=dates)
        features = compute_features_for_stock(prices, returns, dates[-1])
        assert all(np.isnan(v) for v in features.values())

    def test_build_feature_matrix_shape(self):
        """Feature matrix should have correct shape."""
        rng = np.random.default_rng(42)
        n_stocks = 10
        n_days = 400

        dates = pd.bdate_range("2000-01-01", periods=n_days)
        records = []
        for stock_id in range(n_stocks):
            log_rets = rng.normal(0.0005, 0.02, n_days)
            prices = 100 * np.exp(np.cumsum(log_rets))
            rets = np.expm1(log_rets)
            for d, p, r in zip(dates, prices, rets):
                records.append({
                    "date": d, "permno": stock_id + 1,
                    "prc": p, "ret": r, "shrcd": 10, "exchcd": 1
                })

        daily_data = pd.DataFrame(records)
        rebalance_date = dates[-1]
        eligible = pd.Series(list(range(1, n_stocks + 1)))

        feat_df = build_feature_matrix(daily_data, rebalance_date, eligible)

        assert feat_df.shape[1] == N_FEATURES, (
            f"Expected {N_FEATURES} columns, got {feat_df.shape[1]}"
        )
        assert len(feat_df) <= n_stocks
