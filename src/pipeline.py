"""
Walk-forward training and scoring pipeline.

Implements the paper's out-of-sample evaluation protocol:
- Initial training block ending ~1994
- 5-year out-of-sample blocks through 2019
- Hyperparameter retuning every 5 years
- Chronological 90/10 train/validation split within each training block
- Frozen model parameters during each 5-year OOS block

Walk-forward schedule (primary replication):
  Block 1: Train 1980-1994, OOS 1995-1999
  Block 2: Train 1980-1999, OOS 2000-2004
  Block 3: Train 1980-2004, OOS 2005-2009
  Block 4: Train 1980-2009, OOS 2010-2014
  Block 5: Train 1980-2014, OOS 2015-2019

This uses an expanding window (all prior data used for training).

Performance: Uses vectorized feature panel pre-computation for speed.
"""

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

from src.models import BaseRankingModel, create_model, tune_hyperparameters, ALL_MODEL_NAMES
from src.features import (
    build_feature_matrix, compute_ex_ante_volatility, FEATURE_NAMES,
    build_feature_panel, build_feature_matrix_from_panel, build_vol_panel,
)
from src.data_loader import (
    apply_eligibility_filters,
    compute_forward_21day_return,
    assign_decile_labels,
)
from src.metrics import compute_monthly_metrics

logger = logging.getLogger(__name__)

# Walk-forward schedule: (train_end, oos_start, oos_end)
WALK_FORWARD_BLOCKS = [
    ("1994-12-31", "1995-01-01", "1999-12-31"),
    ("1999-12-31", "2000-01-01", "2004-12-31"),
    ("2004-12-31", "2005-01-01", "2009-12-31"),
    ("2009-12-31", "2010-01-01", "2014-12-31"),
    ("2014-12-31", "2015-01-01", "2019-12-31"),
]

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

DATA_DIR = Path(__file__).parent.parent / "data"


def build_grouped_dataset(
    daily_data: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    feature_panel: Optional[Dict] = None,
    fwd_ret_panel: Optional[Dict] = None,
    eligibility_panel: Optional[Dict] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[pd.Timestamp], List[pd.Series]]:
    """
    Build grouped monthly dataset for learning-to-rank models.

    Each month is a query; each stock within that month is a document.
    Labels are cross-sectional deciles based on forward 21-day returns.

    Parameters
    ----------
    daily_data : pd.DataFrame
        Full daily panel.
    rebalance_dates : pd.DatetimeIndex
        Monthly rebalance dates.
    start_date : str, optional
        Filter rebalance dates from this date.
    end_date : str, optional
        Filter rebalance dates to this date.
    feature_panel : dict, optional
        Pre-computed feature panel from build_feature_panel().
    fwd_ret_panel : dict, optional
        Pre-computed forward return panel.
    eligibility_panel : dict, optional
        Pre-computed eligibility panel.

    Returns
    -------
    tuple
        (X_list, y_list, dates, permno_lists)
        X_list: list of feature matrices per month
        y_list: list of decile label arrays per month
        dates: list of rebalance dates
        permno_lists: list of permno Series per month
    """
    dates_filtered = rebalance_dates
    if start_date:
        dates_filtered = dates_filtered[dates_filtered >= start_date]
    if end_date:
        dates_filtered = dates_filtered[dates_filtered <= end_date]

    X_list = []
    y_list = []
    date_list = []
    permno_lists = []

    all_dates = list(rebalance_dates)

    for tau_m in dates_filtered:
        # Find next rebalance date for forward return computation
        tau_m_idx = all_dates.index(tau_m) if tau_m in all_dates else -1
        if tau_m_idx < 0 or tau_m_idx >= len(all_dates) - 1:
            continue

        # Get eligible stocks
        if eligibility_panel and tau_m in eligibility_panel:
            eligible = eligibility_panel[tau_m]
        else:
            eligible = apply_eligibility_filters(daily_data, tau_m)
        if len(eligible) < 20:
            continue

        # Build feature matrix (use pre-computed panel if available)
        if feature_panel is not None:
            feat_df = build_feature_matrix_from_panel(feature_panel, tau_m, eligible)
        else:
            feat_df = build_feature_matrix(daily_data, tau_m, eligible)
        if len(feat_df) < 20:
            continue

        # Compute forward 21-day returns for labels
        if fwd_ret_panel and tau_m in fwd_ret_panel:
            forward_rets = fwd_ret_panel[tau_m]
        else:
            forward_rets = compute_forward_21day_return(
                daily_data, tau_m, pd.Series(feat_df.index.tolist())
            )

        # Align features and labels
        common_permnos = feat_df.index.intersection(forward_rets.index)
        if len(common_permnos) < 20:
            continue

        feat_aligned = feat_df.loc[common_permnos]
        fwd_aligned = forward_rets[common_permnos]

        # Assign decile labels
        labels = assign_decile_labels(fwd_aligned)
        if labels.isna().all():
            continue

        # Drop stocks with NaN labels
        valid_mask = labels.notna()
        feat_aligned = feat_aligned[valid_mask]
        labels = labels[valid_mask]

        if len(feat_aligned) < 10:
            continue

        X_list.append(feat_aligned.values.astype(np.float32))
        y_list.append(labels.values.astype(np.float32))
        date_list.append(tau_m)
        permno_lists.append(pd.Series(feat_aligned.index.tolist()))

    logger.info(
        f"Built grouped dataset: {len(X_list)} months "
        f"({start_date} to {end_date})"
    )
    return X_list, y_list, date_list, permno_lists


def split_train_val(
    X_list: List[np.ndarray],
    y_list: List[np.ndarray],
    val_fraction: float = 0.1,
) -> Tuple[List, List, List, List]:
    """
    Chronological 90/10 train/validation split.

    Parameters
    ----------
    X_list : list
        Feature matrices per query.
    y_list : list
        Label arrays per query.
    val_fraction : float
        Fraction of data to use for validation (from the end).

    Returns
    -------
    tuple
        (X_train, y_train, X_val, y_val)
    """
    n = len(X_list)
    split_idx = int(n * (1 - val_fraction))

    X_train = X_list[:split_idx]
    y_train = y_list[:split_idx]
    X_val = X_list[split_idx:]
    y_val = y_list[split_idx:]

    return X_train, y_train, X_val, y_val


def _precompute_eligibility_panel(
    daily_data: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    cache_path: Optional[Path] = None,
    min_price: float = 1.0,
    min_history_days: int = 252,
) -> Dict[pd.Timestamp, pd.Series]:
    """
    Pre-compute eligible stock universe for all rebalance dates (vectorized).

    Uses pivot-based approach to check price and history filters efficiently.

    Parameters
    ----------
    daily_data : pd.DataFrame
        Full daily panel.
    rebalance_dates : pd.DatetimeIndex
        Monthly rebalance dates.
    cache_path : Path, optional
        Cache path.
    min_price : float
        Minimum price threshold.
    min_history_days : int
        Minimum valid history days required.

    Returns
    -------
    dict
        Mapping from rebalance_date -> pd.Series of eligible permnos.
    """
    from src.data_loader import SHARE_CODES

    if cache_path and cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    logger.info("Pre-computing eligibility panel (vectorized)...")

    # Apply share code and exchange filters once
    filtered = daily_data.copy()
    if "shrcd" in filtered.columns:
        filtered = filtered[filtered["shrcd"].isin(SHARE_CODES)]
    if "exchcd" in filtered.columns:
        filtered = filtered[filtered["exchcd"] == 1]

    # Pivot price and return data
    prc_wide = filtered.pivot_table(
        index="date", columns="permno", values="prc", aggfunc="last"
    ).sort_index()
    ret_wide = filtered.pivot_table(
        index="date", columns="permno", values="ret", aggfunc="last"
    ).sort_index()

    all_dates = prc_wide.index

    # Pre-compute rolling count of valid returns (for history filter)
    # Use 400-day lookback window
    valid_count = ret_wide.notna().astype(int).rolling(400, min_periods=1).sum()

    eligibility_panel = {}
    for tau_m in rebalance_dates:
        available = all_dates[all_dates <= tau_m]
        if len(available) == 0:
            continue
        tau_idx = all_dates.get_loc(available[-1])

        # Price filter at tau_m
        prc_t = prc_wide.iloc[tau_idx]
        price_ok = prc_t.notna() & (prc_t > min_price)

        # History filter: need min_history_days valid returns in last 400 days
        hist_ok = valid_count.iloc[tau_idx] >= min_history_days

        eligible_mask = price_ok & hist_ok
        eligible_permnos = pd.Series(
            prc_wide.columns[eligible_mask].tolist(), name="permno"
        )
        eligibility_panel[tau_m] = eligible_permnos

    if cache_path:
        cache_path.parent.mkdir(exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(eligibility_panel, f)

    return eligibility_panel


def _precompute_fwd_return_panel(
    daily_data: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    cache_path: Optional[Path] = None,
) -> Dict[pd.Timestamp, pd.Series]:
    """
    Pre-compute forward 21-day returns for all rebalance dates (vectorized).

    Uses a pivot-based approach to compute all forward returns at once.

    Parameters
    ----------
    daily_data : pd.DataFrame
        Full daily panel.
    rebalance_dates : pd.DatetimeIndex
        Monthly rebalance dates.
    cache_path : Path, optional
        Cache path.

    Returns
    -------
    dict
        Mapping from rebalance_date -> pd.Series of forward returns indexed by permno.
    """
    if cache_path and cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    logger.info("Pre-computing forward return panel (vectorized)...")

    # Pivot to wide format
    import warnings
    ret_wide = daily_data.pivot_table(
        index="date", columns="permno", values="ret", aggfunc="last"
    ).sort_index()

    all_dates = ret_wide.index
    log1p_ret = np.log1p(ret_wide.fillna(0))

    # Rolling 21-day forward return: shift by -21 and compute rolling sum
    # We compute rolling 21-day cumulative return at each date
    # Then for rebalance date tau_m, the forward return is the 21-day return
    # starting the day after tau_m

    fwd_ret_panel = {}
    for tau_m in rebalance_dates:
        # Find the index position of tau_m
        available = all_dates[all_dates <= tau_m]
        if len(available) == 0:
            continue
        tau_idx = all_dates.get_loc(available[-1])

        # Forward 21 days: indices tau_idx+1 to tau_idx+21
        end_idx = tau_idx + 21
        if end_idx >= len(all_dates):
            continue

        # Compound returns over the 21-day window
        window_log_rets = log1p_ret.iloc[tau_idx + 1: end_idx + 1]
        fwd_cum_ret = np.expm1(window_log_rets.sum(axis=0))
        # Replace zeros from fillna(0) with NaN for stocks with no data
        has_data = ret_wide.iloc[tau_idx + 1: end_idx + 1].notna().any(axis=0)
        fwd_cum_ret = fwd_cum_ret.where(has_data)

        fwd_ret_panel[tau_m] = fwd_cum_ret.dropna()

    if cache_path:
        cache_path.parent.mkdir(exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(fwd_ret_panel, f)

    return fwd_ret_panel


def run_walk_forward_pipeline(
    daily_data: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    model_names: Optional[List[str]] = None,
    n_tuning_trials: int = 3,
    save_scores: bool = True,
    scores_cache_path: Optional[Path] = None,
) -> Dict[str, Dict]:
    """
    Run the full walk-forward training and scoring pipeline.

    For each model and each walk-forward block:
    1. Pre-compute feature panel, eligibility panel, and forward return panel
    2. Build training dataset from all data before OOS start
    3. Tune hyperparameters using chronological 90/10 split
    4. Retrain on full training data with best hyperparameters
    5. Score all OOS months using frozen model

    Parameters
    ----------
    daily_data : pd.DataFrame
        Full daily panel.
    rebalance_dates : pd.DatetimeIndex
        Monthly rebalance dates.
    model_names : list, optional
        Models to run. Defaults to all 8 models.
    n_tuning_trials : int
        Number of hyperparameter tuning trials.
    save_scores : bool
        Whether to save monthly scores to disk.
    scores_cache_path : Path, optional
        Path to save/load cached scores.

    Returns
    -------
    dict
        Nested dict: model_name -> {
            'monthly_scores': dict[date -> pd.Series],
            'monthly_vols': dict[date -> pd.Series],
            'monthly_realized_rets': dict[date -> pd.Series],
            'monthly_labels': dict[date -> pd.Series],
            'monthly_permnos': dict[date -> pd.Series],
            'ranking_metrics': list[dict],
        }
    """
    if model_names is None:
        model_names = ALL_MODEL_NAMES

    # Check cache
    if scores_cache_path and scores_cache_path.exists():
        logger.info(f"Loading cached scores from {scores_cache_path}")
        with open(scores_cache_path, "rb") as f:
            return pickle.load(f)

    results = {name: {
        "monthly_scores": {},
        "monthly_vols": {},
        "monthly_realized_rets": {},
        "monthly_labels": {},
        "monthly_permnos": {},
        "ranking_metrics": [],
    } for name in model_names}

    # -----------------------------------------------------------------------
    # Pre-compute all panels once (vectorized, much faster than per-stock loops)
    # -----------------------------------------------------------------------
    logger.info("Pre-computing feature panel (vectorized)...")
    feat_cache = DATA_DIR / "feature_panel.pkl"
    feature_panel = build_feature_panel(daily_data, rebalance_dates, cache_path=feat_cache)

    logger.info("Pre-computing volatility panel...")
    vol_cache = DATA_DIR / "vol_panel.pkl"
    vol_panel = build_vol_panel(daily_data, rebalance_dates, cache_path=vol_cache)

    logger.info("Pre-computing eligibility panel...")
    elig_cache = DATA_DIR / "eligibility_panel.pkl"
    eligibility_panel = _precompute_eligibility_panel(
        daily_data, rebalance_dates, cache_path=elig_cache
    )

    logger.info("Pre-computing forward return panel...")
    fwd_cache = DATA_DIR / "fwd_ret_panel.pkl"
    fwd_ret_panel = _precompute_fwd_return_panel(
        daily_data, rebalance_dates, cache_path=fwd_cache
    )

    # Use fwd_ret_panel as realized returns (21-day forward ≈ monthly return)
    # This avoids a second full pivot of the daily panel
    monthly_realized_rets = fwd_ret_panel

    for block_idx, (train_end, oos_start, oos_end) in enumerate(WALK_FORWARD_BLOCKS):
        logger.info(
            f"\n=== Walk-forward block {block_idx + 1}: "
            f"Train to {train_end}, OOS {oos_start}-{oos_end} ==="
        )

        # Build training dataset (expanding window: all data from start to train_end)
        X_train_all, y_train_all, train_dates, _ = build_grouped_dataset(
            daily_data, rebalance_dates,
            start_date=None, end_date=train_end,
            feature_panel=feature_panel,
            fwd_ret_panel=fwd_ret_panel,
            eligibility_panel=eligibility_panel,
        )

        if len(X_train_all) < 10:
            logger.warning(f"Insufficient training data for block {block_idx + 1}")
            continue

        # Chronological 90/10 split for hyperparameter tuning
        X_train, y_train, X_val, y_val = split_train_val(X_train_all, y_train_all)

        # Build OOS dataset
        X_oos, y_oos, oos_dates, oos_permnos = build_grouped_dataset(
            daily_data, rebalance_dates,
            start_date=oos_start, end_date=oos_end,
            feature_panel=feature_panel,
            fwd_ret_panel=fwd_ret_panel,
            eligibility_panel=eligibility_panel,
        )

        if len(X_oos) == 0:
            logger.warning(f"No OOS data for block {block_idx + 1}")
            continue

        logger.info(
            f"Training months: {len(X_train_all)}, "
            f"OOS months: {len(X_oos)}"
        )

        # Train and score each model
        for model_name in model_names:
            logger.info(f"  Training {model_name}...")

            try:
                # Tune hyperparameters (skip for heuristics)
                if model_name not in ("Random", "JT", "Baz"):
                    best_hp = tune_hyperparameters(
                        model_name, X_train, y_train, X_val, y_val,
                        n_trials=n_tuning_trials
                    )
                else:
                    best_hp = {}

                # Retrain on full training data with best hyperparameters
                model = create_model(model_name, best_hp)
                model.fit(X_train_all, y_train_all, X_val, y_val)

                # Score OOS months
                for i, (tau_m, X_q, y_q, permnos) in enumerate(
                    zip(oos_dates, X_oos, y_oos, oos_permnos)
                ):
                    scores = model.predict(X_q)
                    score_series = pd.Series(
                        scores, index=permnos.values, name="score"
                    )

                    # Get ex-ante volatilities from pre-computed panel
                    if tau_m in vol_panel:
                        vols = vol_panel[tau_m].reindex(permnos.values)
                    else:
                        eligible = pd.Series(permnos.values)
                        vols = compute_ex_ante_volatility(daily_data, tau_m, eligible)

                    # Get realized returns
                    if tau_m in monthly_realized_rets:
                        realized_rets = monthly_realized_rets[tau_m]
                    else:
                        realized_rets = pd.Series(dtype=float)

                    # Store results
                    results[model_name]["monthly_scores"][tau_m] = score_series
                    results[model_name]["monthly_vols"][tau_m] = vols
                    results[model_name]["monthly_realized_rets"][tau_m] = realized_rets
                    results[model_name]["monthly_labels"][tau_m] = pd.Series(
                        y_q, index=permnos.values
                    )
                    results[model_name]["monthly_permnos"][tau_m] = permnos

                    # Compute ranking metrics
                    metrics = compute_monthly_metrics(y_q, scores, k=100)
                    metrics["date"] = tau_m
                    results[model_name]["ranking_metrics"].append(metrics)

                logger.info(
                    f"  {model_name}: scored {len(oos_dates)} OOS months"
                )

            except Exception as e:
                logger.error(f"  {model_name} failed in block {block_idx + 1}: {e}")
                import traceback
                traceback.print_exc()
                continue

    # Save scores cache
    if save_scores and scores_cache_path:
        scores_cache_path.parent.mkdir(exist_ok=True)
        with open(scores_cache_path, "wb") as f:
            pickle.dump(results, f)
        logger.info(f"Saved scores to {scores_cache_path}")

    return results


def _precompute_realized_returns(
    daily_data: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
) -> Dict[pd.Timestamp, pd.Series]:
    """
    Pre-compute next-month realized returns for all rebalance dates (vectorized).

    Returns mapping from tau_m to pd.Series of returns indexed by permno.
    The return for tau_m is the compounded return from tau_m+1 to tau_{m+1}.
    """
    import warnings

    # Pivot to wide format
    ret_wide = daily_data.pivot_table(
        index="date", columns="permno", values="ret", aggfunc="last"
    ).sort_index()

    all_dates = ret_wide.index
    log1p_ret = np.log1p(ret_wide.fillna(0))

    monthly_rets = {}
    rebal_list = list(rebalance_dates)

    for i, tau_m in enumerate(rebal_list[:-1]):
        tau_next = rebal_list[i + 1]

        # Find index positions
        avail_m = all_dates[all_dates <= tau_m]
        avail_next = all_dates[all_dates <= tau_next]
        if len(avail_m) == 0 or len(avail_next) == 0:
            continue

        idx_m = all_dates.get_loc(avail_m[-1])
        idx_next = all_dates.get_loc(avail_next[-1])

        if idx_next <= idx_m:
            continue

        # Compound returns from idx_m+1 to idx_next (inclusive)
        window_log = log1p_ret.iloc[idx_m + 1: idx_next + 1]
        cum_ret = np.expm1(window_log.sum(axis=0))

        # Mask stocks with no data in the window
        has_data = ret_wide.iloc[idx_m + 1: idx_next + 1].notna().any(axis=0)
        cum_ret = cum_ret.where(has_data)

        monthly_rets[tau_m] = cum_ret.dropna()

    return monthly_rets
