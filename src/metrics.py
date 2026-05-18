"""
Ranking quality metrics for cross-sectional momentum evaluation.

Implements:
1. Kendall's Tau: rank correlation between predicted and realized rankings
2. NDCG@K (long side): normalized discounted cumulative gain for top-K stocks
3. NDCG@K (short side): NDCG with reversed relevance for bottom-K stocks

All metrics are computed monthly and averaged across out-of-sample months.

Custom implementation — Context7 found no library equivalent for the exact
paper-specific grouped monthly NDCG with decile relevance labels.
"""

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from typing import List, Optional, Tuple


def compute_kendall_tau(
    true_labels: np.ndarray,
    predicted_scores: np.ndarray,
) -> float:
    """
    Compute Kendall's Tau rank correlation between predicted scores and true labels.

    Higher predicted score should correspond to higher true label (relevance).

    Parameters
    ----------
    true_labels : np.ndarray
        True relevance labels (e.g., decile 1-10).
    predicted_scores : np.ndarray
        Model-predicted scores (higher = better predicted rank).

    Returns
    -------
    float
        Kendall's Tau in [-1, 1]. Positive = correct ordering.
    """
    if len(true_labels) < 2:
        return np.nan

    # Remove NaN pairs
    mask = ~(np.isnan(true_labels) | np.isnan(predicted_scores))
    if mask.sum() < 2:
        return np.nan

    tau, _ = kendalltau(predicted_scores[mask], true_labels[mask])
    return float(tau)


def compute_dcg_at_k(
    relevance_scores: np.ndarray,
    k: int,
) -> float:
    """
    Compute Discounted Cumulative Gain at K.

    DCG@K = sum_{i=1}^{K} (2^rel_i - 1) / log2(i + 1)

    Parameters
    ----------
    relevance_scores : np.ndarray
        Relevance scores in the order they are ranked (position 1 first).
    k : int
        Cutoff rank.

    Returns
    -------
    float
        DCG@K value.
    """
    k = min(k, len(relevance_scores))
    if k == 0:
        return 0.0

    gains = np.power(2.0, relevance_scores[:k]) - 1.0
    discounts = np.log2(np.arange(2, k + 2))  # log2(2), log2(3), ..., log2(k+1)
    return float(np.sum(gains / discounts))


def compute_ideal_dcg_at_k(
    relevance_scores: np.ndarray,
    k: int,
) -> float:
    """
    Compute Ideal DCG@K (IDCG@K) by sorting relevance scores in descending order.

    Parameters
    ----------
    relevance_scores : np.ndarray
        All relevance scores in the query.
    k : int
        Cutoff rank.

    Returns
    -------
    float
        IDCG@K value.
    """
    ideal_order = np.sort(relevance_scores)[::-1]
    return compute_dcg_at_k(ideal_order, k)


def compute_ndcg_at_k(
    true_labels: np.ndarray,
    predicted_scores: np.ndarray,
    k: int = 100,
) -> float:
    """
    Compute NDCG@K for the long side (top-K stocks by predicted score).

    Ranks stocks by predicted score (descending), then computes NDCG
    using true decile labels as relevance.

    Parameters
    ----------
    true_labels : np.ndarray
        True relevance labels (decile 1-10, higher = more relevant).
    predicted_scores : np.ndarray
        Model-predicted scores (higher = better predicted rank).
    k : int
        Cutoff rank (default 100 for long side).

    Returns
    -------
    float
        NDCG@K in [0, 1].
    """
    if len(true_labels) < 2:
        return np.nan

    # Remove NaN pairs
    mask = ~(np.isnan(true_labels) | np.isnan(predicted_scores))
    if mask.sum() < 2:
        return np.nan

    labels = true_labels[mask]
    scores = predicted_scores[mask]

    # Rank by predicted score descending (best predicted = rank 1)
    rank_order = np.argsort(scores)[::-1]
    ranked_labels = labels[rank_order]

    # Compute DCG@K and IDCG@K
    dcg = compute_dcg_at_k(ranked_labels, k)
    idcg = compute_ideal_dcg_at_k(labels, k)

    if idcg <= 0:
        return 0.0

    return float(dcg / idcg)


def compute_ndcg_short_at_k(
    true_labels: np.ndarray,
    predicted_scores: np.ndarray,
    k: int = 100,
) -> float:
    """
    Compute NDCG@K for the short side (bottom-K stocks by predicted score).

    For the short side, we reverse relevance: the worst future-return decile
    (decile 1) should be ranked first by the model (lowest predicted score).

    Implementation: reverse both the predicted scores and relevance labels,
    then compute standard NDCG@K.

    Parameters
    ----------
    true_labels : np.ndarray
        True relevance labels (decile 1-10, where 1 = worst future return).
    predicted_scores : np.ndarray
        Model-predicted scores (lower = better short candidate).
    k : int
        Cutoff rank (default 100 for short side).

    Returns
    -------
    float
        Short-side NDCG@K in [0, 1].
    """
    if len(true_labels) < 2:
        return np.nan

    # Remove NaN pairs
    mask = ~(np.isnan(true_labels) | np.isnan(predicted_scores))
    if mask.sum() < 2:
        return np.nan

    labels = true_labels[mask]
    scores = predicted_scores[mask]

    # Reverse relevance: decile 1 (worst) becomes most relevant for shorts
    max_label = np.max(labels)
    reversed_labels = max_label + 1 - labels  # decile 1 -> max, decile 10 -> 1

    # Rank by predicted score ascending (lowest score = best short candidate)
    rank_order = np.argsort(scores)  # ascending
    ranked_reversed_labels = reversed_labels[rank_order]

    # Compute DCG@K and IDCG@K with reversed labels
    dcg = compute_dcg_at_k(ranked_reversed_labels, k)
    idcg = compute_ideal_dcg_at_k(reversed_labels, k)

    if idcg <= 0:
        return 0.0

    return float(dcg / idcg)


def compute_monthly_metrics(
    true_labels: np.ndarray,
    predicted_scores: np.ndarray,
    k: int = 100,
) -> dict:
    """
    Compute all three ranking metrics for a single month.

    Parameters
    ----------
    true_labels : np.ndarray
        True decile labels (1-10).
    predicted_scores : np.ndarray
        Model scores.
    k : int
        NDCG cutoff.

    Returns
    -------
    dict
        Dictionary with keys: 'kendall_tau', 'ndcg_long', 'ndcg_short'.
    """
    return {
        "kendall_tau": compute_kendall_tau(true_labels, predicted_scores),
        "ndcg_long": compute_ndcg_at_k(true_labels, predicted_scores, k),
        "ndcg_short": compute_ndcg_short_at_k(true_labels, predicted_scores, k),
    }


def aggregate_monthly_metrics(
    monthly_metrics: List[dict],
) -> dict:
    """
    Average ranking metrics across all out-of-sample months.

    Parameters
    ----------
    monthly_metrics : list of dict
        List of monthly metric dictionaries.

    Returns
    -------
    dict
        Averaged metrics with keys: 'kendall_tau', 'ndcg_long', 'ndcg_short'.
    """
    if not monthly_metrics:
        return {"kendall_tau": np.nan, "ndcg_long": np.nan, "ndcg_short": np.nan}

    df = pd.DataFrame(monthly_metrics)
    return {
        "kendall_tau": float(df["kendall_tau"].mean()),
        "ndcg_long": float(df["ndcg_long"].mean()),
        "ndcg_short": float(df["ndcg_short"].mean()),
    }


def compute_performance_metrics(
    monthly_returns: pd.Series,
    annualization_factor: int = 12,
) -> dict:
    """
    Compute portfolio performance metrics from monthly return series.

    Metrics: annualized return, annualized volatility, Sharpe ratio,
    downside deviation, max drawdown, Sortino ratio, Calmar ratio,
    percent positive months, avg profit / avg loss.

    Parameters
    ----------
    monthly_returns : pd.Series
        Monthly strategy returns.
    annualization_factor : int
        Number of periods per year (12 for monthly).

    Returns
    -------
    dict
        Performance metrics dictionary.
    """
    if len(monthly_returns) < 2:
        return {}

    rets = monthly_returns.dropna()
    n = len(rets)

    # Annualized return
    ann_return = float(rets.mean() * annualization_factor)

    # Annualized volatility
    ann_vol = float(rets.std() * np.sqrt(annualization_factor))

    # Sharpe ratio
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan

    # Downside deviation (annualized)
    negative_rets = rets[rets < 0]
    if len(negative_rets) > 0:
        downside_dev = float(
            np.sqrt((negative_rets**2).mean()) * np.sqrt(annualization_factor)
        )
    else:
        downside_dev = 0.0

    # Sortino ratio
    sortino = ann_return / downside_dev if downside_dev > 0 else np.nan

    # Maximum drawdown
    cumulative = (1 + rets).cumprod()
    rolling_max = cumulative.cummax()
    drawdown = (cumulative - rolling_max) / rolling_max
    max_dd = float(drawdown.min())

    # Calmar ratio
    calmar = ann_return / abs(max_dd) if max_dd < 0 else np.nan

    # Percent positive months
    pct_positive = float((rets > 0).mean())

    # Average profit / average loss
    profits = rets[rets > 0]
    losses = rets[rets < 0]
    avg_profit = float(profits.mean()) if len(profits) > 0 else 0.0
    avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
    profit_loss_ratio = abs(avg_profit / avg_loss) if avg_loss != 0 else np.nan

    return {
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "downside_dev": downside_dev,
        "max_drawdown": max_dd,
        "sortino": sortino,
        "calmar": calmar,
        "pct_positive": pct_positive,
        "avg_profit": avg_profit,
        "avg_loss": avg_loss,
        "profit_loss_ratio": profit_loss_ratio,
        "n_months": n,
    }
