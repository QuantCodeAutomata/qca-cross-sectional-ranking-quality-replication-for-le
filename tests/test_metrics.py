"""
Tests for ranking metrics: Kendall's Tau, NDCG@K (long and short sides).

Validates:
- Mathematical properties (NDCG in [0,1], Tau in [-1,1])
- Edge cases (empty data, single point, ties)
- Known expected outcomes (perfect ranking, reverse ranking)
- Paper methodology adherence (decile relevance labels, k=100 cutoff)
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.metrics import (
    compute_kendall_tau,
    compute_dcg_at_k,
    compute_ideal_dcg_at_k,
    compute_ndcg_at_k,
    compute_ndcg_short_at_k,
    compute_monthly_metrics,
    aggregate_monthly_metrics,
    compute_performance_metrics,
)


# ---------------------------------------------------------------------------
# Kendall's Tau tests
# ---------------------------------------------------------------------------

class TestKendallTau:
    """Tests for Kendall's Tau rank correlation."""

    def test_perfect_positive_correlation(self):
        """Perfect ranking should give Tau = 1.0."""
        labels = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
        scores = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
        tau = compute_kendall_tau(labels, scores)
        assert abs(tau - 1.0) < 1e-6, f"Expected 1.0, got {tau}"

    def test_perfect_negative_correlation(self):
        """Reverse ranking should give Tau = -1.0."""
        labels = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
        scores = np.array([10, 9, 8, 7, 6, 5, 4, 3, 2, 1], dtype=float)
        tau = compute_kendall_tau(labels, scores)
        assert abs(tau + 1.0) < 1e-6, f"Expected -1.0, got {tau}"

    def test_random_ranking_near_zero(self):
        """Random ranking should have Tau near 0 on average."""
        rng = np.random.default_rng(42)
        taus = []
        for _ in range(100):
            labels = rng.permutation(np.arange(1, 101, dtype=float))
            scores = rng.random(100)
            tau = compute_kendall_tau(labels, scores)
            taus.append(tau)
        mean_tau = np.mean(taus)
        assert abs(mean_tau) < 0.1, f"Random Tau should be near 0, got {mean_tau}"

    def test_tau_range(self):
        """Kendall's Tau must be in [-1, 1]."""
        rng = np.random.default_rng(123)
        for _ in range(50):
            n = rng.integers(5, 200)
            labels = rng.random(n)
            scores = rng.random(n)
            tau = compute_kendall_tau(labels, scores)
            if not np.isnan(tau):
                assert -1.0 <= tau <= 1.0, f"Tau out of range: {tau}"

    def test_single_element_returns_nan(self):
        """Single element should return NaN."""
        tau = compute_kendall_tau(np.array([5.0]), np.array([3.0]))
        assert np.isnan(tau)

    def test_empty_returns_nan(self):
        """Empty arrays should return NaN."""
        tau = compute_kendall_tau(np.array([]), np.array([]))
        assert np.isnan(tau)

    def test_nan_handling(self):
        """NaN values should be excluded from computation."""
        labels = np.array([1, 2, np.nan, 4, 5], dtype=float)
        scores = np.array([1, 2, 3, 4, 5], dtype=float)
        tau = compute_kendall_tau(labels, scores)
        # Should compute on non-NaN pairs: (1,1), (2,2), (4,4), (5,5) -> perfect
        assert not np.isnan(tau)
        assert tau > 0.9


# ---------------------------------------------------------------------------
# DCG and NDCG tests
# ---------------------------------------------------------------------------

class TestDCG:
    """Tests for DCG and NDCG computations."""

    def test_dcg_perfect_order(self):
        """DCG with relevance in descending order should equal IDCG."""
        relevance = np.array([10, 9, 8, 7, 6], dtype=float)
        dcg = compute_dcg_at_k(relevance, k=5)
        idcg = compute_ideal_dcg_at_k(relevance, k=5)
        assert abs(dcg - idcg) < 1e-6

    def test_dcg_formula(self):
        """Verify DCG formula: sum (2^rel_i - 1) / log2(i+1)."""
        relevance = np.array([3, 2, 3, 0, 1, 2], dtype=float)
        k = 6
        expected = sum(
            (2**r - 1) / np.log2(i + 2)
            for i, r in enumerate(relevance[:k])
        )
        dcg = compute_dcg_at_k(relevance, k=k)
        assert abs(dcg - expected) < 1e-6

    def test_ndcg_range(self):
        """NDCG must be in [0, 1]."""
        rng = np.random.default_rng(42)
        for _ in range(100):
            n = rng.integers(10, 500)
            labels = rng.integers(1, 11, size=n).astype(float)
            scores = rng.random(n)
            ndcg = compute_ndcg_at_k(labels, scores, k=100)
            if not np.isnan(ndcg):
                assert 0.0 <= ndcg <= 1.0, f"NDCG out of range: {ndcg}"

    def test_ndcg_perfect_ranking(self):
        """Perfect ranking should give NDCG = 1.0."""
        labels = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 20, dtype=float)
        # Perfect scores: higher label = higher score
        scores = labels.copy()
        ndcg = compute_ndcg_at_k(labels, scores, k=100)
        assert abs(ndcg - 1.0) < 1e-6, f"Perfect NDCG should be 1.0, got {ndcg}"

    def test_ndcg_k100_cutoff(self):
        """NDCG@100 should only consider top 100 ranked items."""
        n = 500
        labels = np.arange(1, n + 1, dtype=float)
        # Scores that perfectly rank top 100 but randomly rank the rest
        scores = np.zeros(n)
        scores[-100:] = np.arange(100, 200, dtype=float)  # top 100 by label
        scores[:-100] = np.random.default_rng(42).random(n - 100)

        ndcg = compute_ndcg_at_k(labels, scores, k=100)
        assert ndcg > 0.5, f"NDCG@100 should be high for good top-100 ranking: {ndcg}"

    def test_ndcg_short_reversed_relevance(self):
        """Short-side NDCG should reward ranking worst stocks first.

        For perfect short ranking: stocks with label 1 (worst future return)
        should have the LOWEST predicted scores (ranked first in ascending sort).
        So scores = labels gives label 1 -> score 1 (lowest) -> ranked first.
        """
        labels = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 20, dtype=float)

        # Perfect short ranking: label 1 (worst) has lowest score -> ranked first
        scores_perfect_short = labels.copy()  # label 1 -> score 1 (lowest)
        ndcg_short = compute_ndcg_short_at_k(labels, scores_perfect_short, k=100)
        assert abs(ndcg_short - 1.0) < 1e-6, (
            f"Perfect short NDCG should be 1.0, got {ndcg_short}"
        )

    def test_ndcg_short_range(self):
        """Short-side NDCG must be in [0, 1]."""
        rng = np.random.default_rng(42)
        for _ in range(100):
            n = rng.integers(10, 500)
            labels = rng.integers(1, 11, size=n).astype(float)
            scores = rng.random(n)
            ndcg_short = compute_ndcg_short_at_k(labels, scores, k=100)
            if not np.isnan(ndcg_short):
                assert 0.0 <= ndcg_short <= 1.0, f"Short NDCG out of range: {ndcg_short}"

    def test_ndcg_small_universe(self):
        """NDCG@100 with fewer than 100 stocks should still work."""
        labels = np.array([1, 2, 3, 4, 5], dtype=float)
        scores = np.array([1, 2, 3, 4, 5], dtype=float)
        ndcg = compute_ndcg_at_k(labels, scores, k=100)
        assert not np.isnan(ndcg)
        assert 0.0 <= ndcg <= 1.0

    def test_ndcg_single_element_returns_nan(self):
        """Single element should return NaN."""
        ndcg = compute_ndcg_at_k(np.array([5.0]), np.array([3.0]), k=100)
        assert np.isnan(ndcg)

    def test_ndcg_decile_labels(self):
        """Test with paper-style decile labels (1-10)."""
        n = 300
        rng = np.random.default_rng(42)
        labels = rng.integers(1, 11, size=n).astype(float)
        scores = rng.random(n)

        ndcg_long = compute_ndcg_at_k(labels, scores, k=100)
        ndcg_short = compute_ndcg_short_at_k(labels, scores, k=100)

        assert 0.0 <= ndcg_long <= 1.0
        assert 0.0 <= ndcg_short <= 1.0


# ---------------------------------------------------------------------------
# Monthly metrics aggregation tests
# ---------------------------------------------------------------------------

class TestMonthlyMetrics:
    """Tests for monthly metrics computation and aggregation."""

    def test_compute_monthly_metrics_keys(self):
        """Monthly metrics should have required keys."""
        labels = np.arange(1, 11, dtype=float).repeat(30)
        scores = np.random.default_rng(42).random(300)
        metrics = compute_monthly_metrics(labels, scores, k=100)

        assert "kendall_tau" in metrics
        assert "ndcg_long" in metrics
        assert "ndcg_short" in metrics

    def test_aggregate_empty_list(self):
        """Aggregating empty list should return NaN values."""
        result = aggregate_monthly_metrics([])
        assert np.isnan(result["kendall_tau"])
        assert np.isnan(result["ndcg_long"])
        assert np.isnan(result["ndcg_short"])

    def test_aggregate_single_month(self):
        """Aggregating single month should return that month's values."""
        metrics = [{"kendall_tau": 0.05, "ndcg_long": 0.6, "ndcg_short": 0.55}]
        result = aggregate_monthly_metrics(metrics)
        assert abs(result["kendall_tau"] - 0.05) < 1e-6
        assert abs(result["ndcg_long"] - 0.6) < 1e-6

    def test_aggregate_multiple_months(self):
        """Aggregation should average across months."""
        metrics = [
            {"kendall_tau": 0.02, "ndcg_long": 0.55, "ndcg_short": 0.54},
            {"kendall_tau": 0.04, "ndcg_long": 0.57, "ndcg_short": 0.56},
        ]
        result = aggregate_monthly_metrics(metrics)
        assert abs(result["kendall_tau"] - 0.03) < 1e-6
        assert abs(result["ndcg_long"] - 0.56) < 1e-6


# ---------------------------------------------------------------------------
# Performance metrics tests
# ---------------------------------------------------------------------------

class TestPerformanceMetrics:
    """Tests for portfolio performance metrics."""

    def test_sharpe_positive_returns(self):
        """Positive mean returns should give positive Sharpe."""
        import pandas as pd
        rets = pd.Series([0.01] * 60)  # 1% per month
        perf = compute_performance_metrics(rets)
        assert perf["sharpe"] > 0

    def test_annualization(self):
        """Annualized return should be ~12x monthly return for small returns."""
        import pandas as pd
        monthly_ret = 0.01
        rets = pd.Series([monthly_ret] * 120)
        perf = compute_performance_metrics(rets)
        # Annualized return ≈ 12 * monthly_ret for small returns
        assert abs(perf["ann_return"] - monthly_ret * 12) < 0.01

    def test_max_drawdown_negative(self):
        """Max drawdown should be negative or zero."""
        import pandas as pd
        rets = pd.Series([0.05, -0.10, 0.03, -0.05, 0.02])
        perf = compute_performance_metrics(rets)
        assert perf["max_drawdown"] <= 0

    def test_pct_positive_range(self):
        """Percent positive months should be in [0, 1]."""
        import pandas as pd
        rets = pd.Series(np.random.default_rng(42).normal(0.01, 0.05, 100))
        perf = compute_performance_metrics(rets)
        assert 0.0 <= perf["pct_positive"] <= 1.0

    def test_empty_returns(self):
        """Empty return series should return empty dict."""
        import pandas as pd
        perf = compute_performance_metrics(pd.Series([], dtype=float))
        assert perf == {}

    def test_single_return(self):
        """Single return should return empty dict (need at least 2)."""
        import pandas as pd
        perf = compute_performance_metrics(pd.Series([0.05]))
        assert perf == {}


# ---------------------------------------------------------------------------
# Regression tests with known outcomes
# ---------------------------------------------------------------------------

class TestRegressionMetrics:
    """Regression tests with known expected outcomes."""

    def test_ndcg_known_example(self):
        """
        Test NDCG with a known example.

        With labels [3, 2, 3, 0, 1, 2] and perfect scores,
        NDCG@6 should be 1.0.
        """
        labels = np.array([3, 2, 3, 0, 1, 2], dtype=float)
        # Perfect scores: higher label = higher score
        scores = labels.copy()
        ndcg = compute_ndcg_at_k(labels, scores, k=6)
        assert abs(ndcg - 1.0) < 1e-6

    def test_tau_known_example(self):
        """
        Test Kendall's Tau with a known example.

        For [1,2,3,4] vs [2,1,4,3]: 4 concordant, 2 discordant pairs.
        Tau = (4-2) / C(4,2) = 2/6 = 1/3.
        """
        labels = np.array([1, 2, 3, 4], dtype=float)
        scores = np.array([2, 1, 4, 3], dtype=float)
        tau = compute_kendall_tau(labels, scores)
        expected = 1.0 / 3.0
        assert abs(tau - expected) < 0.01, f"Expected {expected:.4f}, got {tau:.4f}"

    def test_ltr_better_than_random_ndcg(self):
        """
        LTR-like scores should produce higher NDCG than random scores.

        This validates the paper's core hypothesis at the metric level.
        """
        rng = np.random.default_rng(42)
        n = 500
        labels = rng.integers(1, 11, size=n).astype(float)

        # "LTR" scores: correlated with labels + noise
        ltr_scores = labels + rng.normal(0, 2, n)

        # Random scores
        random_scores = rng.random(n)

        ndcg_ltr = compute_ndcg_at_k(labels, ltr_scores, k=100)
        ndcg_random = compute_ndcg_at_k(labels, random_scores, k=100)

        assert ndcg_ltr > ndcg_random, (
            f"LTR NDCG ({ndcg_ltr:.4f}) should exceed random ({ndcg_random:.4f})"
        )
