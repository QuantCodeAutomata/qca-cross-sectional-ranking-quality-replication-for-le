"""
Portfolio construction and backtesting module.

Implements the paper's long-short portfolio construction:
- Select top-100 stocks as longs, bottom-100 as shorts
- Apply inverse-volatility scaling to 15% target annualized volatility
- Compute monthly strategy returns

Also implements decile portfolio construction for Exp 3.

Formula (paper):
r_CSM = (1/n_tau_m) * sum_i X_i * (sigma_tgt / sigma_i) * r_i

where:
- X_i in {-1, 0, +1} (long/neutral/short)
- sigma_tgt = 0.15 (annualized target volatility)
- sigma_i = ex-ante annualized volatility of stock i
- r_i = realized next-month return
- n_tau_m = number of selected names (200 in normal months)
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Portfolio parameters
SIGMA_TGT = 0.15  # 15% annualized target volatility
N_LONG = 100      # Number of long positions
N_SHORT = 100     # Number of short positions
N_DECILES = 10    # Number of decile portfolios


def construct_long_short_portfolio(
    scores: pd.Series,
    ex_ante_vols: pd.Series,
    realized_returns: pd.Series,
    n_long: int = N_LONG,
    n_short: int = N_SHORT,
    sigma_tgt: float = SIGMA_TGT,
) -> Tuple[float, pd.Series]:
    """
    Construct the long-short portfolio and compute its monthly return.

    Selects top n_long stocks as longs and bottom n_short as shorts.
    Applies inverse-volatility scaling to sigma_tgt.

    Parameters
    ----------
    scores : pd.Series
        Model scores indexed by permno (higher = better long candidate).
    ex_ante_vols : pd.Series
        Annualized ex-ante volatility indexed by permno.
    realized_returns : pd.Series
        Realized next-month returns indexed by permno.
    n_long : int
        Number of long positions.
    n_short : int
        Number of short positions.
    sigma_tgt : float
        Target annualized volatility.

    Returns
    -------
    tuple
        (strategy_return, position_series)
        strategy_return: float, monthly portfolio return
        position_series: pd.Series with values in {-1, 0, 1}
    """
    # Align all series on common index
    common_idx = scores.index.intersection(ex_ante_vols.index).intersection(
        realized_returns.index
    )

    if len(common_idx) == 0:
        return np.nan, pd.Series(dtype=float)

    scores = scores[common_idx]
    vols = ex_ante_vols[common_idx]
    rets = realized_returns[common_idx]

    n_stocks = len(common_idx)

    # Fallback rule if universe < 200
    actual_n_long = min(n_long, n_stocks // 2)
    actual_n_short = min(n_short, n_stocks // 2)

    if actual_n_long == 0 or actual_n_short == 0:
        return np.nan, pd.Series(dtype=float)

    # Stable sort by score (descending for longs, ascending for shorts)
    # Use stable sort with permno as tiebreaker
    sorted_idx = scores.sort_values(ascending=False, kind="stable").index

    long_permnos = sorted_idx[:actual_n_long]
    short_permnos = sorted_idx[-actual_n_short:]

    # Build position vector
    positions = pd.Series(0, index=common_idx, dtype=float)
    positions[long_permnos] = 1.0
    positions[short_permnos] = -1.0

    n_selected = actual_n_long + actual_n_short

    # Compute strategy return with inverse-volatility scaling
    # r_CSM = (1/n) * sum_i X_i * (sigma_tgt / sigma_i) * r_i
    strategy_return = 0.0
    for permno in common_idx:
        x_i = positions[permno]
        if x_i == 0:
            continue

        sigma_i = vols[permno]
        r_i = rets[permno]

        if np.isnan(sigma_i) or sigma_i <= 0 or np.isnan(r_i):
            continue

        # Inverse-volatility scaling
        vol_scale = sigma_tgt / sigma_i
        strategy_return += x_i * vol_scale * r_i

    strategy_return /= n_selected

    return float(strategy_return), positions


def construct_decile_portfolios(
    scores: pd.Series,
    ex_ante_vols: pd.Series,
    realized_returns: pd.Series,
    n_deciles: int = N_DECILES,
    sigma_tgt: float = SIGMA_TGT,
) -> Dict[int, float]:
    """
    Construct decile portfolios and compute their monthly returns.

    Partitions the ranked universe into n_deciles equal-sized groups.
    Decile 1 = lowest scores (worst predicted), Decile 10 = highest scores (best predicted).

    Parameters
    ----------
    scores : pd.Series
        Model scores indexed by permno.
    ex_ante_vols : pd.Series
        Annualized ex-ante volatility indexed by permno.
    realized_returns : pd.Series
        Realized next-month returns indexed by permno.
    n_deciles : int
        Number of decile portfolios.
    sigma_tgt : float
        Target annualized volatility.

    Returns
    -------
    dict
        Dictionary mapping decile number (1-10) to portfolio return.
    """
    # Align all series
    common_idx = scores.index.intersection(ex_ante_vols.index).intersection(
        realized_returns.index
    )

    if len(common_idx) < n_deciles:
        return {d: np.nan for d in range(1, n_deciles + 1)}

    scores = scores[common_idx]
    vols = ex_ante_vols[common_idx]
    rets = realized_returns[common_idx]

    n_stocks = len(common_idx)

    # Stable sort by score ascending (decile 1 = lowest score)
    sorted_idx = scores.sort_values(ascending=True, kind="stable").index

    # Assign deciles: floor(N/10) per decile, remainder distributed from top
    base_size = n_stocks // n_deciles
    remainder = n_stocks % n_deciles

    decile_returns = {}
    start = 0

    for d in range(1, n_deciles + 1):
        # Distribute remainder to top deciles
        extra = 1 if (n_deciles - d) < remainder else 0
        end = start + base_size + extra

        decile_permnos = sorted_idx[start:end]
        n_d = len(decile_permnos)

        if n_d == 0:
            decile_returns[d] = np.nan
            start = end
            continue

        # Compute decile return with inverse-volatility scaling
        dec_return = 0.0
        valid_count = 0

        for permno in decile_permnos:
            sigma_i = vols[permno]
            r_i = rets[permno]

            if np.isnan(sigma_i) or sigma_i <= 0 or np.isnan(r_i):
                continue

            vol_scale = sigma_tgt / sigma_i
            dec_return += vol_scale * r_i
            valid_count += 1

        if valid_count > 0:
            decile_returns[d] = dec_return / n_d
        else:
            decile_returns[d] = np.nan

        start = end

    return decile_returns


def compute_strategy_returns(
    monthly_scores: Dict[pd.Timestamp, pd.Series],
    monthly_vols: Dict[pd.Timestamp, pd.Series],
    monthly_realized_rets: Dict[pd.Timestamp, pd.Series],
    n_long: int = N_LONG,
    n_short: int = N_SHORT,
    sigma_tgt: float = SIGMA_TGT,
) -> pd.Series:
    """
    Compute monthly strategy returns for the full out-of-sample period.

    Parameters
    ----------
    monthly_scores : dict
        Mapping from rebalance date to score series.
    monthly_vols : dict
        Mapping from rebalance date to volatility series.
    monthly_realized_rets : dict
        Mapping from rebalance date to realized return series.
    n_long : int
        Number of long positions.
    n_short : int
        Number of short positions.
    sigma_tgt : float
        Target annualized volatility.

    Returns
    -------
    pd.Series
        Monthly strategy returns indexed by rebalance date.
    """
    strategy_rets = {}

    for date in sorted(monthly_scores.keys()):
        if date not in monthly_vols or date not in monthly_realized_rets:
            continue

        ret, _ = construct_long_short_portfolio(
            monthly_scores[date],
            monthly_vols[date],
            monthly_realized_rets[date],
            n_long=n_long,
            n_short=n_short,
            sigma_tgt=sigma_tgt,
        )
        strategy_rets[date] = ret

    return pd.Series(strategy_rets, name="strategy_return")


def compute_decile_returns_series(
    monthly_scores: Dict[pd.Timestamp, pd.Series],
    monthly_vols: Dict[pd.Timestamp, pd.Series],
    monthly_realized_rets: Dict[pd.Timestamp, pd.Series],
    n_deciles: int = N_DECILES,
    sigma_tgt: float = SIGMA_TGT,
) -> pd.DataFrame:
    """
    Compute monthly decile portfolio returns for the full out-of-sample period.

    Parameters
    ----------
    monthly_scores : dict
        Mapping from rebalance date to score series.
    monthly_vols : dict
        Mapping from rebalance date to volatility series.
    monthly_realized_rets : dict
        Mapping from rebalance date to realized return series.
    n_deciles : int
        Number of decile portfolios.
    sigma_tgt : float
        Target annualized volatility.

    Returns
    -------
    pd.DataFrame
        Monthly decile returns with columns D1..D10 and D10-D1 spread.
    """
    all_decile_rets = []

    for date in sorted(monthly_scores.keys()):
        if date not in monthly_vols or date not in monthly_realized_rets:
            continue

        dec_rets = construct_decile_portfolios(
            monthly_scores[date],
            monthly_vols[date],
            monthly_realized_rets[date],
            n_deciles=n_deciles,
            sigma_tgt=sigma_tgt,
        )
        dec_rets["date"] = date
        all_decile_rets.append(dec_rets)

    if not all_decile_rets:
        return pd.DataFrame()

    df = pd.DataFrame(all_decile_rets).set_index("date")
    df.columns = [f"D{d}" for d in range(1, n_deciles + 1)]

    # Add long-short spread
    df["D10-D1"] = df["D10"] - df["D1"]

    return df
