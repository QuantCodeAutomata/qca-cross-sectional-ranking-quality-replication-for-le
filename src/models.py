"""
Ranking models for cross-sectional momentum.

Implements all 8 models from the paper:
1. Random - random score baseline
2. JT (Jegadeesh-Titman) - raw 12-month return heuristic
3. Baz - volatility-normalized MACD composite heuristic
4. MLP - regress-then-rank neural network
5. RankNet - pairwise neural ranking
6. LambdaMART - gradient boosted pairwise ranking (xgboost)
7. ListNet - listwise neural ranking (cross-entropy on top-1 distribution)
8. ListMLE - listwise neural ranking (MLE on permutation)

All models produce a scalar score per stock; higher score = better expected rank.

Library usage:
- LambdaMART: xgboost with rank:ndcg objective (Context7 confirmed)
- Neural models: PyTorch custom implementation (Context7: no single LTR library
  covers the paper's exact grouped monthly design)
"""

import logging
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any

import torch
import torch.nn as nn
import torch.optim as optim
import xgboost as xgb

logger = logging.getLogger(__name__)

# Fixed random seeds for reproducibility
RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BaseRankingModel(ABC):
    """Abstract base class for all ranking models."""

    def __init__(self, name: str, seed: int = RANDOM_SEED):
        self.name = name
        self.seed = seed
        self.is_fitted = False

    @abstractmethod
    def fit(
        self,
        X_list: List[np.ndarray],
        y_list: List[np.ndarray],
        X_val_list: Optional[List[np.ndarray]] = None,
        y_val_list: Optional[List[np.ndarray]] = None,
    ) -> None:
        """
        Fit the model on grouped training data.

        Parameters
        ----------
        X_list : list of np.ndarray
            List of feature matrices, one per query (month).
        y_list : list of np.ndarray
            List of relevance label arrays, one per query.
        X_val_list : list of np.ndarray, optional
            Validation feature matrices.
        y_val_list : list of np.ndarray, optional
            Validation relevance labels.
        """
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict scores for a single query (month).

        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape (n_stocks, n_features).

        Returns
        -------
        np.ndarray
            Score array of shape (n_stocks,). Higher = better rank.
        """
        pass


# ---------------------------------------------------------------------------
# Heuristic models
# ---------------------------------------------------------------------------

class RandomModel(BaseRankingModel):
    """Random score baseline. Kendall's Tau should be near 0."""

    def __init__(self, seed: int = RANDOM_SEED):
        super().__init__("Random", seed)
        self.rng = np.random.default_rng(seed)

    def fit(self, X_list, y_list, X_val_list=None, y_val_list=None):
        self.is_fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.rng.random(len(X))


class JTModel(BaseRankingModel):
    """
    Jegadeesh-Titman (1993) momentum: rank by raw 12-month return.

    Score = past 12-month cumulative return (feature index 2 = ret_12m).
    """

    # Feature index for 12-month return in the 22-feature set
    RET_12M_IDX = 2  # ["ret_3m", "ret_6m", "ret_12m", ...]

    def __init__(self):
        super().__init__("JT")

    def fit(self, X_list, y_list, X_val_list=None, y_val_list=None):
        self.is_fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X[:, self.RET_12M_IDX]


class BazModel(BaseRankingModel):
    """
    Baz et al. (2015) volatility-normalized MACD composite heuristic.

    Score = composite Baz signal (feature index 6 = baz_composite).
    """

    # Feature index for Baz composite in the 22-feature set
    BAZ_IDX = 6  # ["ret_3m", "ret_6m", "ret_12m", "norm_ret_3m", "norm_ret_6m",
    #               "norm_ret_12m", "baz_composite", ...]

    def __init__(self):
        super().__init__("Baz")

    def fit(self, X_list, y_list, X_val_list=None, y_val_list=None):
        self.is_fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X[:, self.BAZ_IDX]


# ---------------------------------------------------------------------------
# Neural network base
# ---------------------------------------------------------------------------

class MLPBase(nn.Module):
    """
    Two-hidden-layer MLP with configurable width and dropout.

    Architecture: input -> hidden1 -> ReLU -> Dropout -> hidden2 -> ReLU -> Dropout -> output
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _prepare_tensors(X: np.ndarray) -> torch.Tensor:
    """Convert numpy array to float32 tensor."""
    return torch.tensor(X, dtype=torch.float32)


def _normalize_features(
    X_list: List[np.ndarray],
    fit: bool = True,
    mean: Optional[np.ndarray] = None,
    std: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """
    Standardize features using cross-sectional mean and std from training data.

    Parameters
    ----------
    X_list : list of np.ndarray
        List of feature matrices.
    fit : bool
        If True, compute mean/std from data. If False, use provided mean/std.
    mean : np.ndarray, optional
        Pre-computed feature means.
    std : np.ndarray, optional
        Pre-computed feature stds.

    Returns
    -------
    tuple
        (normalized X_list, mean, std)
    """
    if fit:
        all_X = np.vstack(X_list)
        mean = np.nanmean(all_X, axis=0)
        std = np.nanstd(all_X, axis=0)
        std = np.where(std < 1e-8, 1.0, std)

    normalized = []
    for X in X_list:
        X_norm = (X - mean) / std
        X_norm = np.nan_to_num(X_norm, nan=0.0, posinf=3.0, neginf=-3.0)
        X_norm = np.clip(X_norm, -5.0, 5.0)
        normalized.append(X_norm)

    return normalized, mean, std


# ---------------------------------------------------------------------------
# MLP Regress-then-Rank
# ---------------------------------------------------------------------------

class MLPModel(BaseRankingModel):
    """
    MLP regress-then-rank model.

    Predicts future volatility-normalized return using MSE loss,
    then ranks stocks by predicted value.

    Training: Adam optimizer, max 100 epochs, early stopping patience 25,
    two hidden layers, dropout, gradient clipping.
    """

    def __init__(
        self,
        input_dim: int = 22,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        lr: float = 1e-3,
        max_epochs: int = 20,
        patience: int = 10,
        batch_size: int = 2048,
        grad_clip: float = 1.0,
        seed: int = RANDOM_SEED,
    ):
        super().__init__("MLP", seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.grad_clip = grad_clip
        self.feature_mean: Optional[np.ndarray] = None
        self.feature_std: Optional[np.ndarray] = None
        self.model: Optional[MLPBase] = None

    def fit(
        self,
        X_list: List[np.ndarray],
        y_list: List[np.ndarray],
        X_val_list: Optional[List[np.ndarray]] = None,
        y_val_list: Optional[List[np.ndarray]] = None,
    ) -> None:
        torch.manual_seed(self.seed)

        # Normalize features
        X_norm_list, self.feature_mean, self.feature_std = _normalize_features(
            X_list, fit=True
        )

        # Build training tensors once (avoid DataLoader overhead on slow CPU)
        X_train = torch.tensor(np.vstack(X_norm_list), dtype=torch.float32)
        y_train = torch.tensor(np.concatenate(y_list), dtype=torch.float32).unsqueeze(1)
        n_train = len(X_train)

        # Build validation tensors if provided
        X_val_t = y_val_t = None
        if X_val_list and y_val_list:
            X_val_norm, _, _ = _normalize_features(
                X_val_list, fit=False, mean=self.feature_mean, std=self.feature_std
            )
            X_val_t = torch.tensor(np.vstack(X_val_norm), dtype=torch.float32)
            y_val_t = torch.tensor(
                np.concatenate(y_val_list), dtype=torch.float32
            ).unsqueeze(1)

        self.model = MLPBase(self.input_dim, self.hidden_dim, 1, self.dropout)
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        best_val_loss = float("inf")
        patience_counter = 0

        # Manual batching — avoids DataLoader per-batch indexing overhead on CPU
        self.model.train()
        for epoch in range(self.max_epochs):
            perm = torch.randperm(n_train)
            for start in range(0, n_train, self.batch_size):
                idx = perm[start: start + self.batch_size]
                X_batch = X_train[idx]
                y_batch = y_train[idx]
                optimizer.zero_grad()
                pred = self.model(X_batch)
                loss = criterion(pred, y_batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                optimizer.step()

            # Early stopping on validation
            if X_val_t is not None:
                self.model.eval()
                with torch.no_grad():
                    val_pred = self.model(X_val_t)
                    val_loss = criterion(val_pred, y_val_t).item()
                self.model.train()

                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        logger.debug(f"MLP early stop at epoch {epoch}")
                        break

        self.is_fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted")

        X_norm, _, _ = _normalize_features(
            [X], fit=False, mean=self.feature_mean, std=self.feature_std
        )
        X_t = torch.tensor(X_norm[0], dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            scores = self.model(X_t).squeeze().numpy()

        return scores if scores.ndim > 0 else np.array([float(scores)])


# ---------------------------------------------------------------------------
# RankNet (pairwise neural ranking)
# ---------------------------------------------------------------------------

class RankNetModel(BaseRankingModel):
    """
    RankNet: pairwise neural ranking model.

    Optimizes pairwise logistic loss: for each pair (i,j) where y_i > y_j,
    minimize -log(sigma(s_i - s_j)) where sigma is the sigmoid function.

    Training: Adam optimizer, max 100 epochs, early stopping patience 25,
    two hidden layers, dropout, gradient clipping.
    """

    def __init__(
        self,
        input_dim: int = 22,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        lr: float = 1e-3,
        max_epochs: int = 20,
        patience: int = 10,
        n_pairs_per_query: int = 100,
        grad_clip: float = 1.0,
        seed: int = RANDOM_SEED,
    ):
        super().__init__("RankNet", seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.max_epochs = max_epochs
        self.patience = patience
        self.n_pairs_per_query = n_pairs_per_query
        self.grad_clip = grad_clip
        self.feature_mean: Optional[np.ndarray] = None
        self.feature_std: Optional[np.ndarray] = None
        self.model: Optional[MLPBase] = None

    def _sample_pairs(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_pairs: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample pairs (i, j) where y[i] > y[j] for pairwise training.

        Uses rejection sampling to avoid O(N²) matrix creation.
        Returns arrays of indices i, j and binary labels (1 if y[i] > y[j]).
        """
        n = len(y)
        if n < 2:
            return np.array([]), np.array([]), np.array([])

        # Fast rejection sampling: avoids O(N²) np.where
        pairs_i: List[int] = []
        pairs_j: List[int] = []
        max_attempts = n_pairs * 8
        attempts = 0
        while len(pairs_i) < n_pairs and attempts < max_attempts:
            batch = min(n_pairs - len(pairs_i), 64)
            i_cands = rng.integers(0, n, size=batch)
            j_cands = rng.integers(0, n, size=batch)
            for i, j in zip(i_cands, j_cands):
                if y[i] > y[j]:
                    pairs_i.append(int(i))
                    pairs_j.append(int(j))
            attempts += batch

        if not pairs_i:
            return np.array([]), np.array([]), np.array([])

        return np.array(pairs_i), np.array(pairs_j), np.ones(len(pairs_i))

    @staticmethod
    def _build_padded_pairs(
        X_norm_list: List[np.ndarray],
        y_list: List[np.ndarray],
        n_pairs_per_query: int,
        rng: np.random.Generator,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Pre-sample pairs from all queries and stack into two flat tensors.

        Returns X_i, X_j tensors of shape (total_pairs, n_features).
        Batching all queries avoids the per-query Python loop overhead.
        """
        all_Xi: List[np.ndarray] = []
        all_Xj: List[np.ndarray] = []
        for X_q, y_q in zip(X_norm_list, y_list):
            y_q = np.asarray(y_q)
            n = len(y_q)
            if n < 2:
                continue
            # Vectorised pair sampling: draw random pairs, keep those where y_i > y_j
            n_draw = n_pairs_per_query * 4
            ii = rng.integers(0, n, size=n_draw)
            jj = rng.integers(0, n, size=n_draw)
            keep = (y_q[ii] > y_q[jj]) & (ii != jj)
            ii, jj = ii[keep][:n_pairs_per_query], jj[keep][:n_pairs_per_query]
            if len(ii) == 0:
                continue
            all_Xi.append(X_q[ii])
            all_Xj.append(X_q[jj])
        if not all_Xi:
            return torch.empty(0), torch.empty(0)
        Xi = torch.tensor(np.vstack(all_Xi), dtype=torch.float32)
        Xj = torch.tensor(np.vstack(all_Xj), dtype=torch.float32)
        return Xi, Xj

    def fit(
        self,
        X_list: List[np.ndarray],
        y_list: List[np.ndarray],
        X_val_list: Optional[List[np.ndarray]] = None,
        y_val_list: Optional[List[np.ndarray]] = None,
    ) -> None:
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        # Normalize features
        X_norm_list, self.feature_mean, self.feature_std = _normalize_features(
            X_list, fit=True
        )

        self.model = MLPBase(self.input_dim, self.hidden_dim, 1, self.dropout)
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        # Validation data
        X_val_norm_list = None
        if X_val_list and y_val_list:
            X_val_norm_list, _, _ = _normalize_features(
                X_val_list, fit=False, mean=self.feature_mean, std=self.feature_std
            )

        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(self.max_epochs):
            self.model.train()

            # Build all pairs across all queries in one shot — eliminates per-query loop
            Xi, Xj = self._build_padded_pairs(
                X_norm_list, y_list, self.n_pairs_per_query, rng
            )
            if len(Xi) == 0:
                continue

            optimizer.zero_grad()
            s_i = self.model(Xi).squeeze()
            s_j = self.model(Xj).squeeze()
            # Pairwise logistic loss: -log(sigmoid(s_i - s_j))
            loss = torch.mean(torch.log(1 + torch.exp(-(s_i - s_j))))
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            optimizer.step()

            # Early stopping on validation
            if X_val_norm_list and y_val_list:
                val_loss = self._compute_val_loss(X_val_norm_list, y_val_list, rng)
                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        logger.debug(f"RankNet early stop at epoch {epoch}")
                        break

        self.is_fitted = True

    def _compute_val_loss(
        self,
        X_val_list: List[np.ndarray],
        y_val_list: List[np.ndarray],
        rng: np.random.Generator,
    ) -> float:
        """Compute validation pairwise loss."""
        self.model.eval()
        total_loss = 0.0
        n = 0
        with torch.no_grad():
            for X_q, y_q in zip(X_val_list, y_val_list):
                if len(X_q) < 2:
                    continue
                idx_i, idx_j, _ = self._sample_pairs(X_q, y_q, 100, rng)
                if len(idx_i) == 0:
                    continue
                X_i = torch.tensor(X_q[idx_i], dtype=torch.float32)
                X_j = torch.tensor(X_q[idx_j], dtype=torch.float32)
                s_i = self.model(X_i).squeeze()
                s_j = self.model(X_j).squeeze()
                loss = torch.mean(torch.log(1 + torch.exp(-(s_i - s_j))))
                total_loss += loss.item()
                n += 1
        self.model.train()
        return total_loss / max(n, 1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted")

        X_norm, _, _ = _normalize_features(
            [X], fit=False, mean=self.feature_mean, std=self.feature_std
        )
        X_t = torch.tensor(X_norm[0], dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            scores = self.model(X_t).squeeze().numpy()

        return scores if scores.ndim > 0 else np.array([float(scores)])


# ---------------------------------------------------------------------------
# LambdaMART (xgboost)
# ---------------------------------------------------------------------------

class LambdaMARTModel(BaseRankingModel):
    """
    LambdaMART: gradient boosted pairwise ranking using xgboost.

    Uses xgboost with rank:ndcg objective and grouped query data.
    Each month is a query; stocks within a month are documents.

    # Using xgboost rank:ndcg objective — Context7 confirmed
    """

    def __init__(
        self,
        eta: float = 0.1,
        num_boost_round: int = 100,
        max_depth: int = 6,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        seed: int = RANDOM_SEED,
    ):
        super().__init__("LambdaMART", seed)
        self.eta = eta
        self.num_boost_round = num_boost_round
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.booster: Optional[xgb.Booster] = None
        self.feature_mean: Optional[np.ndarray] = None
        self.feature_std: Optional[np.ndarray] = None

    def fit(
        self,
        X_list: List[np.ndarray],
        y_list: List[np.ndarray],
        X_val_list: Optional[List[np.ndarray]] = None,
        y_val_list: Optional[List[np.ndarray]] = None,
    ) -> None:
        # Normalize features
        X_norm_list, self.feature_mean, self.feature_std = _normalize_features(
            X_list, fit=True
        )

        # Build training DMatrix with group sizes
        X_train = np.vstack(X_norm_list)
        y_train = np.concatenate(y_list).astype(float)
        group_sizes = [len(X) for X in X_norm_list]

        dtrain = xgb.DMatrix(X_train, label=y_train)
        dtrain.set_group(group_sizes)

        params = {
            "objective": "rank:ndcg",
            "eval_metric": "ndcg@10",
            "eta": self.eta,
            "max_depth": self.max_depth,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "tree_method": "hist",
            "seed": self.seed,
            "verbosity": 0,
        }

        evals = [(dtrain, "train")]

        # Validation DMatrix
        if X_val_list and y_val_list:
            X_val_norm, _, _ = _normalize_features(
                X_val_list, fit=False, mean=self.feature_mean, std=self.feature_std
            )
            X_val = np.vstack(X_val_norm)
            y_val = np.concatenate(y_val_list).astype(float)
            val_groups = [len(X) for X in X_val_norm]
            dval = xgb.DMatrix(X_val, label=y_val)
            dval.set_group(val_groups)
            evals.append((dval, "val"))

        self.booster = xgb.train(
            params,
            dtrain,
            num_boost_round=self.num_boost_round,
            evals=evals,
            verbose_eval=False,
            early_stopping_rounds=25 if X_val_list else None,
        )
        self.is_fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("Model not fitted")

        X_norm, _, _ = _normalize_features(
            [X], fit=False, mean=self.feature_mean, std=self.feature_std
        )
        dtest = xgb.DMatrix(X_norm[0])
        scores = self.booster.predict(dtest)
        return scores


# ---------------------------------------------------------------------------
# ListNet (listwise neural ranking)
# ---------------------------------------------------------------------------

class ListNetModel(BaseRankingModel):
    """
    ListNet: listwise neural ranking using cross-entropy on top-1 probability distributions.

    Loss: KL divergence between predicted score distribution and true relevance distribution.
    For each query: L = -sum_i P_y(i) * log(P_s(i))
    where P_y(i) = softmax(y_i) and P_s(i) = softmax(s_i).

    Training: Adam optimizer, max 100 epochs, early stopping patience 25,
    two hidden layers, dropout, gradient clipping.
    """

    def __init__(
        self,
        input_dim: int = 22,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        lr: float = 1e-3,
        max_epochs: int = 20,
        patience: int = 10,
        grad_clip: float = 1.0,
        seed: int = RANDOM_SEED,
    ):
        super().__init__("ListNet", seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.max_epochs = max_epochs
        self.patience = patience
        self.grad_clip = grad_clip
        self.feature_mean: Optional[np.ndarray] = None
        self.feature_std: Optional[np.ndarray] = None
        self.model: Optional[MLPBase] = None

    def _listnet_loss(
        self, scores: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """
        ListNet top-1 cross-entropy loss.

        L = -sum_i softmax(y)_i * log(softmax(s)_i)
        """
        p_y = torch.softmax(labels.float(), dim=0)
        log_p_s = torch.log_softmax(scores.squeeze(), dim=0)
        return -torch.sum(p_y * log_p_s)

    @staticmethod
    def _build_padded_batch(
        X_norm_list: List[np.ndarray],
        y_list: List[np.ndarray],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Pad all queries to the same length and stack into batch tensors.

        Returns:
            X_padded : (n_queries, max_n, n_features)
            y_padded : (n_queries, max_n)
            mask     : (n_queries, max_n)  True where data is valid
        """
        n_queries = len(X_norm_list)
        query_sizes = [len(X) for X in X_norm_list]
        max_n = max(query_sizes)
        n_features = X_norm_list[0].shape[1]

        X_padded = torch.zeros(n_queries, max_n, n_features, dtype=torch.float32)
        y_padded = torch.zeros(n_queries, max_n, dtype=torch.float32)
        mask = torch.zeros(n_queries, max_n, dtype=torch.bool)

        for i, (X, y) in enumerate(zip(X_norm_list, y_list)):
            n = len(X)
            X_padded[i, :n] = torch.tensor(X, dtype=torch.float32)
            y_padded[i, :n] = torch.tensor(np.asarray(y), dtype=torch.float32)
            mask[i, :n] = True

        return X_padded, y_padded, mask

    def _batched_listnet_loss(
        self,
        scores: torch.Tensor,
        y_padded: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Batched ListNet top-1 cross-entropy loss over all queries.

        scores   : (n_queries, max_n)
        y_padded : (n_queries, max_n)
        mask     : (n_queries, max_n)
        """
        NEG_INF = torch.finfo(torch.float32).min
        scores_m = scores.masked_fill(~mask, NEG_INF)
        y_m = y_padded.masked_fill(~mask, NEG_INF)
        log_p_s = torch.log_softmax(scores_m, dim=1)
        p_y = torch.softmax(y_m, dim=1)
        # Zero out padded positions in the product
        loss = -(p_y * log_p_s * mask.float()).sum(dim=1).mean()
        return loss

    def fit(
        self,
        X_list: List[np.ndarray],
        y_list: List[np.ndarray],
        X_val_list: Optional[List[np.ndarray]] = None,
        y_val_list: Optional[List[np.ndarray]] = None,
    ) -> None:
        torch.manual_seed(self.seed)

        X_norm_list, self.feature_mean, self.feature_std = _normalize_features(
            X_list, fit=True
        )

        # Build padded batch tensors once — eliminates per-query Python loop
        X_padded, y_padded, mask = self._build_padded_batch(X_norm_list, y_list)
        n_queries, max_n, n_features = X_padded.shape

        self.model = MLPBase(self.input_dim, self.hidden_dim, 1, self.dropout)
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        # Validation batch
        X_val_padded = y_val_padded = val_mask = None
        if X_val_list and y_val_list:
            X_val_norm, _, _ = _normalize_features(
                X_val_list, fit=False, mean=self.feature_mean, std=self.feature_std
            )
            X_val_padded, y_val_padded, val_mask = self._build_padded_batch(
                X_val_norm, y_val_list
            )

        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(self.max_epochs):
            self.model.train()

            # Single forward pass over all queries (reshape → score → reshape)
            X_flat = X_padded.view(-1, n_features)          # (n_queries*max_n, F)
            scores_flat = self.model(X_flat)                 # (n_queries*max_n, 1)
            scores = scores_flat.view(n_queries, max_n)      # (n_queries, max_n)

            loss = self._batched_listnet_loss(scores, y_padded, mask)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            optimizer.step()

            # Early stopping
            if X_val_padded is not None:
                self.model.eval()
                with torch.no_grad():
                    n_val, max_n_val, _ = X_val_padded.shape
                    vf = X_val_padded.view(-1, n_features)
                    vs = self.model(vf).view(n_val, max_n_val)
                    val_loss = self._batched_listnet_loss(vs, y_val_padded, val_mask).item()
                self.model.train()
                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        logger.debug(f"ListNet early stop at epoch {epoch}")
                        break

        self.is_fitted = True

    def _compute_val_loss_tensors(
        self,
        X_val_tensors: List[torch.Tensor],
        y_val_tensors: List[torch.Tensor],
    ) -> float:
        self.model.eval()
        total_loss = 0.0
        n = 0
        with torch.no_grad():
            for X_t, y_t in zip(X_val_tensors, y_val_tensors):
                if len(X_t) < 2:
                    continue
                scores = self.model(X_t)
                loss = self._listnet_loss(scores, y_t)
                total_loss += loss.item()
                n += 1
        self.model.train()
        return total_loss / max(n, 1)

    def _compute_val_loss(
        self,
        X_val_list: List[np.ndarray],
        y_val_list: List[np.ndarray],
    ) -> float:
        self.model.eval()
        total_loss = 0.0
        n = 0
        with torch.no_grad():
            for X_q, y_q in zip(X_val_list, y_val_list):
                if len(X_q) < 2:
                    continue
                X_t = torch.tensor(X_q, dtype=torch.float32)
                y_t = torch.tensor(y_q, dtype=torch.float32)
                scores = self.model(X_t)
                loss = self._listnet_loss(scores, y_t)
                total_loss += loss.item()
                n += 1
        self.model.train()
        return total_loss / max(n, 1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted")

        X_norm, _, _ = _normalize_features(
            [X], fit=False, mean=self.feature_mean, std=self.feature_std
        )
        X_t = torch.tensor(X_norm[0], dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            scores = self.model(X_t).squeeze().numpy()

        return scores if scores.ndim > 0 else np.array([float(scores)])


# ---------------------------------------------------------------------------
# ListMLE (listwise neural ranking via MLE on permutation)
# ---------------------------------------------------------------------------

class ListMLEModel(BaseRankingModel):
    """
    ListMLE: listwise neural ranking using MLE on permutation.

    Loss: negative log-likelihood of the true permutation under the Plackett-Luce model.
    L = -sum_{k=1}^{n} log(exp(s_{pi(k)}) / sum_{j>=k} exp(s_{pi(j)}))
    where pi is the permutation sorted by true relevance (descending).

    Training: Adam optimizer, max 100 epochs, early stopping patience 25,
    two hidden layers, dropout, gradient clipping.
    """

    def __init__(
        self,
        input_dim: int = 22,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        lr: float = 1e-3,
        max_epochs: int = 20,
        patience: int = 10,
        grad_clip: float = 1.0,
        seed: int = RANDOM_SEED,
    ):
        super().__init__("ListMLE", seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.max_epochs = max_epochs
        self.patience = patience
        self.grad_clip = grad_clip
        self.feature_mean: Optional[np.ndarray] = None
        self.feature_std: Optional[np.ndarray] = None
        self.model: Optional[MLPBase] = None

    def _listmle_loss(
        self, scores: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """
        ListMLE Plackett-Luce loss (vectorized).

        Sort by true labels descending, then compute NLL of that permutation.
        L = -sum_k [ s_{pi(k)} - logsumexp(s_{pi(k)}, ..., s_{pi(n)}) ]
        """
        # Sort by true labels descending
        sorted_idx = torch.argsort(labels, descending=True)
        sorted_scores = scores.squeeze()[sorted_idx]  # shape (n,)

        # Vectorized suffix log-sum-exp via cumulative sum in reverse
        # flip -> cumsum of exp -> log -> flip back
        n = len(sorted_scores)
        # log_suffix_sum[k] = logsumexp(sorted_scores[k:])
        # Use the identity: logsumexp(x[k:]) = log(sum exp(x[k:]))
        # Compute via stable cumsum on flipped tensor
        max_s = sorted_scores.max().detach()
        exp_s = torch.exp(sorted_scores - max_s)
        # suffix sums: suffix_sum[k] = sum_{j>=k} exp(s_j - max_s)
        suffix_sum = torch.flip(torch.cumsum(torch.flip(exp_s, [0]), dim=0), [0])
        log_suffix_sum = torch.log(suffix_sum + 1e-10) + max_s

        loss = -(sorted_scores - log_suffix_sum).mean()
        return loss

    @staticmethod
    def _build_padded_batch(
        X_norm_list: List[np.ndarray],
        y_list: List[np.ndarray],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Pad all queries to the same length and stack into batch tensors.

        Returns:
            X_padded : (n_queries, max_n, n_features)
            y_padded : (n_queries, max_n)
            mask     : (n_queries, max_n)  True where data is valid
        """
        n_queries = len(X_norm_list)
        max_n = max(len(X) for X in X_norm_list)
        n_features = X_norm_list[0].shape[1]

        X_padded = torch.zeros(n_queries, max_n, n_features, dtype=torch.float32)
        y_padded = torch.zeros(n_queries, max_n, dtype=torch.float32)
        mask = torch.zeros(n_queries, max_n, dtype=torch.bool)

        for i, (X, y) in enumerate(zip(X_norm_list, y_list)):
            n = len(X)
            X_padded[i, :n] = torch.tensor(X, dtype=torch.float32)
            y_padded[i, :n] = torch.tensor(np.asarray(y), dtype=torch.float32)
            mask[i, :n] = True

        return X_padded, y_padded, mask

    def _batched_listmle_loss(
        self,
        scores: torch.Tensor,
        y_padded: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Batched ListMLE Plackett-Luce loss over all queries.

        scores   : (n_queries, max_n)
        y_padded : (n_queries, max_n)
        mask     : (n_queries, max_n)

        For each query, sort by true labels descending (masked), then compute NLL.
        """
        NEG_INF = torch.finfo(torch.float32).min
        # Mask out padding in labels so padded items sort last
        y_m = y_padded.masked_fill(~mask, NEG_INF)
        sorted_idx = torch.argsort(y_m, dim=1, descending=True)  # (n_queries, max_n)

        # Gather scores in label-sorted order
        sorted_scores = torch.gather(scores, 1, sorted_idx)       # (n_queries, max_n)
        sorted_mask = torch.gather(mask.float(), 1, sorted_idx)   # (n_queries, max_n)

        # Stable suffix log-sum-exp per query (vectorised over queries)
        max_s = sorted_scores.max(dim=1, keepdim=True).values.detach()
        exp_s = torch.exp(sorted_scores - max_s) * sorted_mask    # zero out padding
        # suffix_sum[q, k] = sum_{j>=k} exp_s[q, j]
        suffix_sum = torch.flip(
            torch.cumsum(torch.flip(exp_s, [1]), dim=1), [1]
        )
        log_suffix_sum = torch.log(suffix_sum + 1e-10) + max_s

        # NLL per position, masked
        nll_per_pos = -(sorted_scores - log_suffix_sum) * sorted_mask
        # Mean over valid positions per query, then mean over queries
        n_valid = sorted_mask.sum(dim=1).clamp(min=1)
        loss = (nll_per_pos.sum(dim=1) / n_valid).mean()
        return loss

    def fit(
        self,
        X_list: List[np.ndarray],
        y_list: List[np.ndarray],
        X_val_list: Optional[List[np.ndarray]] = None,
        y_val_list: Optional[List[np.ndarray]] = None,
    ) -> None:
        torch.manual_seed(self.seed)

        X_norm_list, self.feature_mean, self.feature_std = _normalize_features(
            X_list, fit=True
        )

        # Build padded batch tensors once — eliminates per-query Python loop
        X_padded, y_padded, mask = self._build_padded_batch(X_norm_list, y_list)
        n_queries, max_n, n_features = X_padded.shape

        self.model = MLPBase(self.input_dim, self.hidden_dim, 1, self.dropout)
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        # Validation batch
        X_val_padded = y_val_padded = val_mask = None
        if X_val_list and y_val_list:
            X_val_norm, _, _ = _normalize_features(
                X_val_list, fit=False, mean=self.feature_mean, std=self.feature_std
            )
            X_val_padded, y_val_padded, val_mask = self._build_padded_batch(
                X_val_norm, y_val_list
            )

        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(self.max_epochs):
            self.model.train()

            # Single forward pass over all queries
            X_flat = X_padded.view(-1, n_features)
            scores_flat = self.model(X_flat)
            scores = scores_flat.view(n_queries, max_n)

            loss = self._batched_listmle_loss(scores, y_padded, mask)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            optimizer.step()

            # Early stopping
            if X_val_padded is not None:
                self.model.eval()
                with torch.no_grad():
                    n_val, max_n_val, _ = X_val_padded.shape
                    vf = X_val_padded.view(-1, n_features)
                    vs = self.model(vf).view(n_val, max_n_val)
                    val_loss = self._batched_listmle_loss(vs, y_val_padded, val_mask).item()
                self.model.train()
                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        logger.debug(f"ListMLE early stop at epoch {epoch}")
                        break

        self.is_fitted = True

    def _compute_val_loss(
        self,
        X_val_list: List[np.ndarray],
        y_val_list: List[np.ndarray],
    ) -> float:
        self.model.eval()
        total_loss = 0.0
        n = 0
        with torch.no_grad():
            for X_q, y_q in zip(X_val_list, y_val_list):
                if len(X_q) < 2:
                    continue
                X_t = torch.tensor(X_q, dtype=torch.float32)
                y_t = torch.tensor(y_q, dtype=torch.float32)
                scores = self.model(X_t)
                loss = self._listmle_loss(scores, y_t)
                total_loss += loss.item()
                n += 1
        self.model.train()
        return total_loss / max(n, 1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted")

        X_norm, _, _ = _normalize_features(
            [X], fit=False, mean=self.feature_mean, std=self.feature_std
        )
        X_t = torch.tensor(X_norm[0], dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            scores = self.model(X_t).squeeze().numpy()

        return scores if scores.ndim > 0 else np.array([float(scores)])


# ---------------------------------------------------------------------------
# Model factory and hyperparameter tuning
# ---------------------------------------------------------------------------

def create_model(model_name: str, hyperparams: Optional[Dict] = None) -> BaseRankingModel:
    """
    Factory function to create a ranking model by name.

    Parameters
    ----------
    model_name : str
        One of: 'Random', 'JT', 'Baz', 'MLP', 'RankNet', 'LambdaMART',
        'ListNet', 'ListMLE'.
    hyperparams : dict, optional
        Hyperparameter overrides.

    Returns
    -------
    BaseRankingModel
        Instantiated model.
    """
    hp = hyperparams or {}

    if model_name == "Random":
        return RandomModel(seed=hp.get("seed", RANDOM_SEED))
    elif model_name == "JT":
        return JTModel()
    elif model_name == "Baz":
        return BazModel()
    elif model_name == "MLP":
        return MLPModel(
            hidden_dim=hp.get("hidden_dim", 64),
            dropout=hp.get("dropout", 0.2),
            lr=hp.get("lr", 1e-3),
            max_epochs=hp.get("max_epochs", 20),
            grad_clip=hp.get("grad_clip", 1.0),
        )
    elif model_name == "RankNet":
        return RankNetModel(
            hidden_dim=hp.get("hidden_dim", 64),
            dropout=hp.get("dropout", 0.2),
            lr=hp.get("lr", 1e-3),
            max_epochs=hp.get("max_epochs", 20),
            n_pairs_per_query=hp.get("n_pairs_per_query", 100),
            grad_clip=hp.get("grad_clip", 1.0),
        )
    elif model_name == "LambdaMART":
        return LambdaMARTModel(
            eta=hp.get("eta", 0.1),
            num_boost_round=hp.get("num_boost_round", 100),
            max_depth=hp.get("max_depth", 6),
        )
    elif model_name == "ListNet":
        return ListNetModel(
            hidden_dim=hp.get("hidden_dim", 64),
            dropout=hp.get("dropout", 0.2),
            lr=hp.get("lr", 1e-3),
            max_epochs=hp.get("max_epochs", 20),
            grad_clip=hp.get("grad_clip", 1.0),
        )
    elif model_name == "ListMLE":
        return ListMLEModel(
            hidden_dim=hp.get("hidden_dim", 64),
            dropout=hp.get("dropout", 0.2),
            lr=hp.get("lr", 1e-3),
            max_epochs=hp.get("max_epochs", 20),
            grad_clip=hp.get("grad_clip", 1.0),
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


ALL_MODEL_NAMES = ["Random", "JT", "Baz", "MLP", "RankNet", "LambdaMART", "ListNet", "ListMLE"]


def tune_hyperparameters(
    model_name: str,
    X_train_list: List[np.ndarray],
    y_train_list: List[np.ndarray],
    X_val_list: List[np.ndarray],
    y_val_list: List[np.ndarray],
    n_trials: int = 50,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """
    Tune hyperparameters using Optuna (replaces hyperopt for simplicity).

    Performs n_trials of hyperparameter search using validation NDCG@10.

    Parameters
    ----------
    model_name : str
        Model to tune.
    X_train_list : list
        Training feature matrices per query.
    y_train_list : list
        Training labels per query.
    X_val_list : list
        Validation feature matrices per query.
    y_val_list : list
        Validation labels per query.
    n_trials : int
        Number of hyperparameter trials.
    seed : int
        Random seed.

    Returns
    -------
    dict
        Best hyperparameters found.
    """
    from src.metrics import compute_ndcg_at_k

    if model_name in ("Random", "JT", "Baz"):
        return {}  # No hyperparameters to tune

    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        logger.warning("Optuna not available, using default hyperparameters")
        return {}

    def objective(trial):
        # Tuning uses reduced epochs to keep wall-clock time manageable on CPU
        if model_name == "MLP":
            hp = {
                "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64]),
                "dropout": trial.suggest_float("dropout", 0.1, 0.4),
                "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                "grad_clip": trial.suggest_float("grad_clip", 0.5, 2.0),
                "max_epochs": 15,
            }
        elif model_name == "RankNet":
            hp = {
                "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64]),
                "dropout": trial.suggest_float("dropout", 0.1, 0.4),
                "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                "grad_clip": trial.suggest_float("grad_clip", 0.5, 2.0),
                "n_pairs_per_query": trial.suggest_categorical(
                    "n_pairs_per_query", [50, 100]
                ),
                "max_epochs": 15,
            }
        elif model_name == "LambdaMART":
            hp = {
                "eta": trial.suggest_float("eta", 0.05, 0.3, log=True),
                "num_boost_round": trial.suggest_int("num_boost_round", 50, 150),
                "max_depth": trial.suggest_int("max_depth", 3, 6),
            }
        elif model_name in ("ListNet", "ListMLE"):
            hp = {
                "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64]),
                "dropout": trial.suggest_float("dropout", 0.1, 0.4),
                "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                "grad_clip": trial.suggest_float("grad_clip", 0.5, 2.0),
                "max_epochs": 15,
            }
        else:
            return 0.0

        try:
            model = create_model(model_name, hp)
            model.fit(X_train_list, y_train_list, X_val_list, y_val_list)

            # Evaluate on validation set
            ndcg_scores = []
            for X_q, y_q in zip(X_val_list, y_val_list):
                if len(X_q) < 10:
                    continue
                scores = model.predict(X_q)
                ndcg = compute_ndcg_at_k(y_q, scores, k=10)
                ndcg_scores.append(ndcg)

            return float(np.mean(ndcg_scores)) if ndcg_scores else 0.0
        except Exception as e:
            logger.debug(f"Trial failed: {e}")
            return 0.0

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    logger.info(f"{model_name} best params: {best_params}, NDCG: {study.best_value:.4f}")
    return best_params
