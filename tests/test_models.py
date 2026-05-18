"""
Tests for ranking models.

Validates:
- All 8 models can be instantiated and fit/predict
- Heuristic models use correct feature indices
- Neural models produce valid score arrays
- LambdaMART uses correct xgboost configuration
- Model factory creates correct model types
- Score arrays have correct shape and no NaN
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import (
    RandomModel,
    JTModel,
    BazModel,
    MLPModel,
    RankNetModel,
    LambdaMARTModel,
    ListNetModel,
    ListMLEModel,
    create_model,
    ALL_MODEL_NAMES,
    RANDOM_SEED,
)


def make_grouped_data(
    n_queries: int = 10,
    n_docs_per_query: int = 50,
    n_features: int = 22,
    seed: int = 42,
):
    """Create synthetic grouped ranking data."""
    rng = np.random.default_rng(seed)
    X_list = [
        rng.standard_normal((n_docs_per_query, n_features)).astype(np.float32)
        for _ in range(n_queries)
    ]
    y_list = [
        rng.integers(1, 11, size=n_docs_per_query).astype(np.float32)
        for _ in range(n_queries)
    ]
    return X_list, y_list


# ---------------------------------------------------------------------------
# Heuristic model tests
# ---------------------------------------------------------------------------

class TestHeuristicModels:
    """Tests for Random, JT, and Baz heuristic models."""

    def test_random_model_fit_predict(self):
        """Random model should fit and predict without errors."""
        model = RandomModel(seed=RANDOM_SEED)
        X_list, y_list = make_grouped_data()
        model.fit(X_list, y_list)
        assert model.is_fitted

        scores = model.predict(X_list[0])
        assert scores.shape == (50,)
        assert not np.any(np.isnan(scores))

    def test_random_model_different_seeds(self):
        """Different seeds should produce different scores."""
        X_list, y_list = make_grouped_data()
        model1 = RandomModel(seed=1)
        model2 = RandomModel(seed=2)
        model1.fit(X_list, y_list)
        model2.fit(X_list, y_list)

        scores1 = model1.predict(X_list[0])
        scores2 = model2.predict(X_list[0])
        assert not np.allclose(scores1, scores2)

    def test_jt_model_uses_12m_return(self):
        """JT model should use feature index 2 (ret_12m)."""
        model = JTModel()
        X_list, y_list = make_grouped_data()
        model.fit(X_list, y_list)

        X = X_list[0]
        scores = model.predict(X)
        expected = X[:, JTModel.RET_12M_IDX]
        np.testing.assert_array_equal(scores, expected)

    def test_baz_model_uses_composite(self):
        """Baz model should use feature index 6 (baz_composite)."""
        model = BazModel()
        X_list, y_list = make_grouped_data()
        model.fit(X_list, y_list)

        X = X_list[0]
        scores = model.predict(X)
        expected = X[:, BazModel.BAZ_IDX]
        np.testing.assert_array_equal(scores, expected)

    def test_heuristic_models_no_training_needed(self):
        """Heuristic models should work without training data."""
        for ModelClass in [RandomModel, JTModel, BazModel]:
            model = ModelClass()
            model.fit([], [])
            assert model.is_fitted


# ---------------------------------------------------------------------------
# Neural model tests
# ---------------------------------------------------------------------------

class TestNeuralModels:
    """Tests for MLP, RankNet, ListNet, ListMLE neural models."""

    @pytest.mark.parametrize("ModelClass", [MLPModel, RankNetModel, ListNetModel, ListMLEModel])
    def test_model_fit_predict(self, ModelClass):
        """Neural models should fit and produce valid scores."""
        model = ModelClass(input_dim=22, hidden_dim=32, max_epochs=5)
        X_list, y_list = make_grouped_data(n_queries=5, n_docs_per_query=30)
        model.fit(X_list, y_list)
        assert model.is_fitted

        scores = model.predict(X_list[0])
        assert scores.shape == (30,)
        assert not np.any(np.isnan(scores))

    @pytest.mark.parametrize("ModelClass", [MLPModel, RankNetModel, ListNetModel, ListMLEModel])
    def test_model_score_shape(self, ModelClass):
        """Scores should have same length as input."""
        model = ModelClass(input_dim=22, hidden_dim=32, max_epochs=3)
        X_list, y_list = make_grouped_data(n_queries=3, n_docs_per_query=20)
        model.fit(X_list, y_list)

        for n_stocks in [10, 50, 200]:
            X = np.random.default_rng(42).standard_normal((n_stocks, 22)).astype(np.float32)
            scores = model.predict(X)
            assert scores.shape == (n_stocks,), (
                f"{ModelClass.__name__}: expected ({n_stocks},), got {scores.shape}"
            )

    @pytest.mark.parametrize("ModelClass", [MLPModel, RankNetModel, ListNetModel, ListMLEModel])
    def test_model_predict_before_fit_raises(self, ModelClass):
        """Predicting before fitting should raise RuntimeError."""
        model = ModelClass(input_dim=22, hidden_dim=32)
        X = np.random.default_rng(42).standard_normal((10, 22)).astype(np.float32)
        with pytest.raises(RuntimeError):
            model.predict(X)

    def test_mlp_with_validation(self):
        """MLP should support validation data for early stopping."""
        model = MLPModel(input_dim=22, hidden_dim=32, max_epochs=10, patience=3)
        X_list, y_list = make_grouped_data(n_queries=8, n_docs_per_query=30)
        X_val, y_val = make_grouped_data(n_queries=2, n_docs_per_query=30, seed=99)
        model.fit(X_list, y_list, X_val, y_val)
        assert model.is_fitted

    def test_ranknet_with_validation(self):
        """RankNet should support validation data."""
        model = RankNetModel(input_dim=22, hidden_dim=32, max_epochs=5, patience=3)
        X_list, y_list = make_grouped_data(n_queries=5, n_docs_per_query=20)
        X_val, y_val = make_grouped_data(n_queries=2, n_docs_per_query=20, seed=99)
        model.fit(X_list, y_list, X_val, y_val)
        assert model.is_fitted


# ---------------------------------------------------------------------------
# LambdaMART tests
# ---------------------------------------------------------------------------

class TestLambdaMART:
    """Tests for LambdaMART xgboost model."""

    def test_lambdamart_fit_predict(self):
        """LambdaMART should fit and produce valid scores."""
        model = LambdaMARTModel(num_boost_round=10, max_depth=3)
        X_list, y_list = make_grouped_data(n_queries=10, n_docs_per_query=30)
        model.fit(X_list, y_list)
        assert model.is_fitted

        scores = model.predict(X_list[0])
        assert scores.shape == (30,)
        assert not np.any(np.isnan(scores))

    def test_lambdamart_with_validation(self):
        """LambdaMART should support validation data."""
        model = LambdaMARTModel(num_boost_round=20, max_depth=3)
        X_list, y_list = make_grouped_data(n_queries=8, n_docs_per_query=30)
        X_val, y_val = make_grouped_data(n_queries=2, n_docs_per_query=30, seed=99)
        model.fit(X_list, y_list, X_val, y_val)
        assert model.is_fitted

    def test_lambdamart_score_shape(self):
        """LambdaMART scores should match input size."""
        model = LambdaMARTModel(num_boost_round=5)
        X_list, y_list = make_grouped_data(n_queries=5, n_docs_per_query=20)
        model.fit(X_list, y_list)

        for n_stocks in [10, 50, 100]:
            X = np.random.default_rng(42).standard_normal((n_stocks, 22)).astype(np.float32)
            scores = model.predict(X)
            assert scores.shape == (n_stocks,)

    def test_lambdamart_predict_before_fit_raises(self):
        """Predicting before fitting should raise RuntimeError."""
        model = LambdaMARTModel()
        X = np.random.default_rng(42).standard_normal((10, 22)).astype(np.float32)
        with pytest.raises(RuntimeError):
            model.predict(X)


# ---------------------------------------------------------------------------
# Model factory tests
# ---------------------------------------------------------------------------

class TestModelFactory:
    """Tests for create_model factory function."""

    def test_all_models_created(self):
        """Factory should create all 8 model types."""
        for name in ALL_MODEL_NAMES:
            model = create_model(name)
            assert model is not None
            assert model.name == name

    def test_unknown_model_raises(self):
        """Unknown model name should raise ValueError."""
        with pytest.raises(ValueError):
            create_model("UnknownModel")

    def test_hyperparams_applied(self):
        """Hyperparameters should be applied to model."""
        model = create_model("MLP", {"hidden_dim": 128, "lr": 0.001})
        assert model.hidden_dim == 128
        assert model.lr == 0.001

    def test_lambdamart_hyperparams(self):
        """LambdaMART hyperparameters should be applied."""
        model = create_model("LambdaMART", {"eta": 0.05, "num_boost_round": 200, "max_depth": 4})
        assert model.eta == 0.05
        assert model.num_boost_round == 200
        assert model.max_depth == 4


# ---------------------------------------------------------------------------
# Score quality tests
# ---------------------------------------------------------------------------

class TestScoreQuality:
    """Tests that validate score quality properties."""

    def test_ltr_models_better_than_random_tau(self):
        """
        LTR models should produce higher Kendall's Tau than random on
        data with a clear signal.
        """
        from src.metrics import compute_kendall_tau

        rng = np.random.default_rng(42)
        n_features = 22
        n_stocks = 100

        # Create data where feature 0 (ret_3m) is correlated with labels
        X_list = []
        y_list = []
        for _ in range(20):
            labels = rng.integers(1, 11, size=n_stocks).astype(np.float32)
            X = rng.standard_normal((n_stocks, n_features)).astype(np.float32)
            # Make feature 2 (ret_12m) correlated with labels
            X[:, 2] = labels + rng.normal(0, 2, n_stocks)
            X_list.append(X)
            y_list.append(labels)

        # JT model (uses feature 2)
        jt_model = JTModel()
        jt_model.fit(X_list, y_list)

        # Random model
        random_model = RandomModel(seed=42)
        random_model.fit(X_list, y_list)

        # Evaluate on test query
        X_test = X_list[-1]
        y_test = y_list[-1]

        jt_scores = jt_model.predict(X_test)
        random_scores = random_model.predict(X_test)

        jt_tau = compute_kendall_tau(y_test, jt_scores)
        random_tau = compute_kendall_tau(y_test, random_scores)

        assert jt_tau > random_tau, (
            f"JT Tau ({jt_tau:.4f}) should exceed Random Tau ({random_tau:.4f})"
        )

    def test_all_models_produce_finite_scores(self):
        """All models should produce finite (non-NaN, non-Inf) scores."""
        X_list, y_list = make_grouped_data(n_queries=5, n_docs_per_query=30)

        for name in ALL_MODEL_NAMES:
            model = create_model(name)
            if name == "LambdaMART":
                model = create_model(name, {"num_boost_round": 5})
            elif name in ("MLP", "RankNet", "ListNet", "ListMLE"):
                model = create_model(name, {"max_epochs": 3, "hidden_dim": 32})

            model.fit(X_list, y_list)
            scores = model.predict(X_list[0])

            assert np.all(np.isfinite(scores)), (
                f"{name} produced non-finite scores: {scores}"
            )
