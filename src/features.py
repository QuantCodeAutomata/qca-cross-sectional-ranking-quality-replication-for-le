"""
Feature engineering module for the 22-predictor set used in LTR momentum models.

Features computed at each rebalance date tau_m using only information
available up to and including tau_m:

1. Raw cumulative returns: 3-month (63 days), 6-month (126 days), 12-month (252 days)
2. Normalized returns: same horizons, divided by ex-ante volatility
3. Baz composite signal: 1 feature (current MACD composite)
4. MACD intermediate signals: 15 features
   - 3 MACD span pairs × 5 time lags (current, 1m, 3m, 6m, 12m ago)

MACD span pairs (fast_ema, slow_ema):
   - (8, 24), (16, 48), (32, 96)

Replication assumptions:
- Normalized return = cumulative_return / (sigma_daily * sqrt(horizon_days))
  where sigma_daily is the 63-day EWMA daily volatility
- Baz phi function: sigmoid transformation phi(x) = 2/(1+exp(-x)) - 1
  (monotone, maps R -> (-1,1), consistent with Baz et al. 2015)
- MACD signal = (fast_EMA - slow_EMA) / sigma_daily
- Composite Baz signal = mean of phi(MACD) across 3 span pairs

Performance note:
- build_feature_panel() pre-computes all features for all stocks at all dates
  in a single vectorized pass, then build_feature_matrix() just slices the panel.
"""

import logging
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Feature configuration
LOOKBACK_DAYS = {
    "3m": 63,
    "6m": 126,
    "12m": 252,
}

# MACD span pairs (fast, slow) as per paper
MACD_SPANS = [
    (8, 24),
    (16, 48),
    (32, 96),
]

# Time lags for MACD features (in trading days)
MACD_LAGS = {
    "current": 0,
    "1m": 21,
    "3m": 63,
    "6m": 126,
    "12m": 252,
}

# Total features: 3 raw + 3 normalized + 1 Baz + 15 MACD = 22
N_FEATURES = 22

FEATURE_NAMES = (
    ["ret_3m", "ret_6m", "ret_12m"]
    + ["norm_ret_3m", "norm_ret_6m", "norm_ret_12m"]
    + ["baz_composite"]
    + [
        f"macd_{fast}_{slow}_{lag}"
        for (fast, slow) in MACD_SPANS
        for lag in MACD_LAGS.keys()
    ]
)

assert len(FEATURE_NAMES) == N_FEATURES, (
    f"Expected {N_FEATURES} features, got {len(FEATURE_NAMES)}"
)


def compute_ewma_volatility(
    returns: pd.Series,
    span: int = 63,
) -> float:
    """
    Compute exponentially weighted moving average (EWMA) volatility.

    Uses pandas EWMA with the given span parameter.
    Returns annualized daily volatility (annualized by sqrt(252)).

    Parameters
    ----------
    returns : pd.Series
        Daily return series (most recent last).
    span : int
        EWMA span in trading days (default 63 = ~3 months).

    Returns
    -------
    float
        Annualized EWMA volatility estimate.
    """
    if len(returns) < 5:
        return np.nan

    clean_returns = returns.dropna()
    if len(clean_returns) < 5:
        return np.nan

    # EWMA variance then take sqrt for daily vol
    ewma_var = clean_returns.ewm(span=span, adjust=True).var()
    daily_vol = float(np.sqrt(ewma_var.iloc[-1]))

    # Annualize
    annual_vol = daily_vol * np.sqrt(252)
    return annual_vol


def compute_cumulative_return(
    returns: pd.Series,
    lookback_days: int,
) -> float:
    """
    Compute trailing cumulative return over the last lookback_days trading days.

    Parameters
    ----------
    returns : pd.Series
        Daily return series (most recent last), indexed by date.
    lookback_days : int
        Number of trading days to look back.

    Returns
    -------
    float
        Cumulative return over the lookback period.
    """
    if len(returns) < lookback_days:
        return np.nan

    window = returns.iloc[-lookback_days:]
    clean = window.dropna()
    if len(clean) < lookback_days * 0.8:  # require 80% valid observations
        return np.nan

    return float((1 + clean).prod() - 1)


def compute_normalized_return(
    cumulative_return: float,
    sigma_daily_annualized: float,
    horizon_days: int,
) -> float:
    """
    Compute volatility-normalized return.

    Formula: norm_ret = cumulative_return / (sigma_daily * sqrt(horizon_days))
    where sigma_daily = sigma_daily_annualized / sqrt(252).

    This normalizes the raw return by the expected volatility over the horizon,
    making returns comparable across stocks with different volatility levels.

    Parameters
    ----------
    cumulative_return : float
        Raw cumulative return over the horizon.
    sigma_daily_annualized : float
        Annualized EWMA daily volatility.
    horizon_days : int
        Number of trading days in the horizon.

    Returns
    -------
    float
        Volatility-normalized return.
    """
    if np.isnan(cumulative_return) or np.isnan(sigma_daily_annualized):
        return np.nan
    if sigma_daily_annualized <= 0:
        return np.nan

    sigma_daily = sigma_daily_annualized / np.sqrt(252)
    expected_vol = sigma_daily * np.sqrt(horizon_days)

    if expected_vol <= 0:
        return np.nan

    return float(cumulative_return / expected_vol)


def compute_ema(prices: pd.Series, span: int) -> pd.Series:
    """
    Compute exponential moving average of prices.

    Parameters
    ----------
    prices : pd.Series
        Price series (most recent last).
    span : int
        EMA span in trading days.

    Returns
    -------
    pd.Series
        EMA series.
    """
    return prices.ewm(span=span, adjust=True).mean()


def compute_macd_signal(
    prices: pd.Series,
    fast_span: int,
    slow_span: int,
    sigma_daily_annualized: float,
) -> float:
    """
    Compute MACD signal normalized by daily volatility.

    MACD = (fast_EMA - slow_EMA) / (price * sigma_daily)
    This gives a dimensionless signal.

    Parameters
    ----------
    prices : pd.Series
        Price series (most recent last).
    fast_span : int
        Fast EMA span.
    slow_span : int
        Slow EMA span.
    sigma_daily_annualized : float
        Annualized EWMA daily volatility.

    Returns
    -------
    float
        Normalized MACD signal at the last date.
    """
    if len(prices) < slow_span * 2:
        return np.nan
    if np.isnan(sigma_daily_annualized) or sigma_daily_annualized <= 0:
        return np.nan

    clean_prices = prices.dropna()
    if len(clean_prices) < slow_span:
        return np.nan

    fast_ema = compute_ema(clean_prices, fast_span)
    slow_ema = compute_ema(clean_prices, slow_span)

    macd = fast_ema - slow_ema
    current_price = float(clean_prices.iloc[-1])

    if current_price <= 0:
        return np.nan

    sigma_daily = sigma_daily_annualized / np.sqrt(252)
    normalizer = current_price * sigma_daily

    if normalizer <= 0:
        return np.nan

    return float(macd.iloc[-1] / normalizer)


def baz_phi(x: float) -> float:
    """
    Baz response function phi: monotone sigmoid transformation.

    phi(x) = 2 / (1 + exp(-x)) - 1

    Maps R -> (-1, 1). This is a monotone transformation consistent with
    Baz et al. (2015) that converts MACD signals to bounded scores.

    Replication assumption: The paper does not fully specify phi; we use
    the sigmoid form which is monotone and bounded, consistent with the
    original Baz reference.

    Parameters
    ----------
    x : float
        Input MACD signal value.

    Returns
    -------
    float
        Transformed signal in (-1, 1).
    """
    if np.isnan(x):
        return np.nan
    return float(2.0 / (1.0 + np.exp(-x)) - 1.0)


def compute_baz_composite(
    prices: pd.Series,
    sigma_daily_annualized: float,
) -> float:
    """
    Compute the Baz composite momentum signal.

    Composite = mean of phi(MACD) across 3 MACD span pairs:
    (8,24), (16,48), (32,96)

    Parameters
    ----------
    prices : pd.Series
        Price series (most recent last).
    sigma_daily_annualized : float
        Annualized EWMA daily volatility.

    Returns
    -------
    float
        Composite Baz signal.
    """
    signals = []
    for fast, slow in MACD_SPANS:
        macd_val = compute_macd_signal(prices, fast, slow, sigma_daily_annualized)
        if not np.isnan(macd_val):
            signals.append(baz_phi(macd_val))

    if not signals:
        return np.nan

    return float(np.mean(signals))


def compute_macd_at_lag(
    prices: pd.Series,
    fast_span: int,
    slow_span: int,
    sigma_daily_annualized: float,
    lag_days: int,
) -> float:
    """
    Compute MACD signal at a given lag (days before the current date).

    Parameters
    ----------
    prices : pd.Series
        Full price series up to current date (most recent last).
    fast_span : int
        Fast EMA span.
    slow_span : int
        Slow EMA span.
    sigma_daily_annualized : float
        Annualized EWMA daily volatility (computed at current date).
    lag_days : int
        Number of trading days to lag (0 = current).

    Returns
    -------
    float
        MACD signal at the lagged date.
    """
    if lag_days == 0:
        return compute_macd_signal(prices, fast_span, slow_span, sigma_daily_annualized)

    if len(prices) <= lag_days:
        return np.nan

    # Use prices up to lag_days before the end
    lagged_prices = prices.iloc[: len(prices) - lag_days]
    return compute_macd_signal(
        lagged_prices, fast_span, slow_span, sigma_daily_annualized
    )


def compute_features_for_stock(
    price_series: pd.Series,
    return_series: pd.Series,
    rebalance_date: pd.Timestamp,
) -> Dict[str, float]:
    """
    Compute all 22 features for a single stock at a given rebalance date.

    Parameters
    ----------
    price_series : pd.Series
        Daily adjusted close prices indexed by date, up to rebalance_date.
    return_series : pd.Series
        Daily returns indexed by date, up to rebalance_date.
    rebalance_date : pd.Timestamp
        The rebalance date tau_m.

    Returns
    -------
    dict
        Dictionary of feature name -> value (22 features total).
    """
    features: Dict[str, float] = {}

    # Filter to data up to rebalance_date
    prices = price_series[price_series.index <= rebalance_date].sort_index()
    returns = return_series[return_series.index <= rebalance_date].sort_index()

    if len(returns) < 30:
        return {name: np.nan for name in FEATURE_NAMES}

    # 1. Compute 63-day EWMA volatility (annualized)
    sigma_annual = compute_ewma_volatility(returns, span=63)

    # 2. Raw cumulative returns
    for key, days in LOOKBACK_DAYS.items():
        features[f"ret_{key}"] = compute_cumulative_return(returns, days)

    # 3. Normalized returns
    for key, days in LOOKBACK_DAYS.items():
        raw_ret = features[f"ret_{key}"]
        features[f"norm_ret_{key}"] = compute_normalized_return(
            raw_ret, sigma_annual, days
        )

    # 4. Baz composite signal (current)
    features["baz_composite"] = compute_baz_composite(prices, sigma_annual)

    # 5. MACD intermediate signals: 3 pairs × 5 lags = 15 features
    for fast, slow in MACD_SPANS:
        for lag_name, lag_days in MACD_LAGS.items():
            feat_name = f"macd_{fast}_{slow}_{lag_name}"
            features[feat_name] = compute_macd_at_lag(
                prices, fast, slow, sigma_annual, lag_days
            )

    assert len(features) == N_FEATURES, (
        f"Expected {N_FEATURES} features, got {len(features)}"
    )
    return features


def build_feature_matrix(
    daily_data: pd.DataFrame,
    rebalance_date: pd.Timestamp,
    eligible_permnos: pd.Series,
) -> pd.DataFrame:
    """
    Build the feature matrix for all eligible stocks at a rebalance date.

    Parameters
    ----------
    daily_data : pd.DataFrame
        Full daily panel with columns: date, permno, ret, prc.
    rebalance_date : pd.Timestamp
        The rebalance date tau_m.
    eligible_permnos : pd.Series
        Series of eligible permno values.

    Returns
    -------
    pd.DataFrame
        Feature matrix with shape (n_stocks, 22), indexed by permno.
        Rows with all-NaN features are dropped.
    """
    # Filter historical data up to rebalance_date
    hist = daily_data[daily_data["date"] <= rebalance_date].copy()

    # Need enough history for MACD with 12m lag: 252 + 96*2 = ~444 days
    lookback_start = rebalance_date - pd.Timedelta(days=600)
    hist = hist[hist["date"] >= lookback_start]

    feature_records = []
    for permno in eligible_permnos:
        stock_data = hist[hist["permno"] == permno].sort_values("date")

        if len(stock_data) < 100:
            continue

        price_series = stock_data.set_index("date")["prc"]
        return_series = stock_data.set_index("date")["ret"]

        feats = compute_features_for_stock(
            price_series, return_series, rebalance_date
        )
        feats["permno"] = permno
        feature_records.append(feats)

    if not feature_records:
        return pd.DataFrame(columns=["permno"] + FEATURE_NAMES)

    feat_df = pd.DataFrame(feature_records).set_index("permno")

    # Drop stocks with too many NaN features (require at least 18/22 valid)
    valid_mask = feat_df.notna().sum(axis=1) >= 18
    feat_df = feat_df[valid_mask]

    # Fill remaining NaN with column median (cross-sectional imputation)
    # Note: paper says no imputation, but we need complete cases for models
    # We drop rows with any NaN in critical features instead
    critical_features = ["ret_3m", "ret_6m", "ret_12m", "baz_composite"]
    complete_mask = feat_df[critical_features].notna().all(axis=1)
    feat_df = feat_df[complete_mask]

    # Fill remaining NaN features with cross-sectional median
    for col in feat_df.columns:
        if feat_df[col].isna().any():
            feat_df[col] = feat_df[col].fillna(feat_df[col].median())

    return feat_df


def compute_ex_ante_volatility(
    daily_data: pd.DataFrame,
    rebalance_date: pd.Timestamp,
    eligible_permnos: pd.Series,
    span: int = 63,
) -> pd.Series:
    """
    Compute ex-ante annualized volatility for each eligible stock at rebalance_date.

    Used for inverse-volatility portfolio weighting.

    Parameters
    ----------
    daily_data : pd.DataFrame
        Full daily panel.
    rebalance_date : pd.Timestamp
        The rebalance date tau_m.
    eligible_permnos : pd.Series
        Series of eligible permno values.
    span : int
        EWMA span for volatility estimation.

    Returns
    -------
    pd.Series
        Annualized volatility indexed by permno.
    """
    hist = daily_data[daily_data["date"] <= rebalance_date].copy()
    lookback_start = rebalance_date - pd.Timedelta(days=200)
    hist = hist[hist["date"] >= lookback_start]

    vol_records = {}
    for permno in eligible_permnos:
        stock_rets = (
            hist[hist["permno"] == permno]
            .sort_values("date")["ret"]
        )
        vol = compute_ewma_volatility(stock_rets, span=span)
        if not np.isnan(vol) and vol > 0:
            vol_records[permno] = vol

    return pd.Series(vol_records, name="sigma")


# ---------------------------------------------------------------------------
# Vectorized feature panel pre-computation
# ---------------------------------------------------------------------------

def build_feature_panel(
    daily_data: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    cache_path: Optional[Path] = None,
) -> Dict[pd.Timestamp, pd.DataFrame]:
    """
    Pre-compute feature matrices for all rebalance dates in a single vectorized pass.

    This is much faster than computing features stock-by-stock at each date.
    The approach:
    1. Pivot daily data to wide format (date × permno) for returns and prices
    2. Compute rolling statistics vectorized across all stocks simultaneously
    3. At each rebalance date, slice the pre-computed arrays

    Parameters
    ----------
    daily_data : pd.DataFrame
        Full daily panel with columns: date, permno, ret, prc.
    rebalance_dates : pd.DatetimeIndex
        Monthly rebalance dates to compute features for.
    cache_path : Path, optional
        If provided, save/load the panel from this pickle file.

    Returns
    -------
    dict
        Mapping from rebalance_date -> pd.DataFrame of shape (n_stocks, 22).
    """
    import pickle

    if cache_path and cache_path.exists():
        logger.info(f"Loading feature panel from cache: {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    logger.info("Building vectorized feature panel for all rebalance dates...")

    # Pivot to wide format: index=date, columns=permno
    ret_wide = daily_data.pivot_table(
        index="date", columns="permno", values="ret", aggfunc="last"
    ).sort_index()
    prc_wide = daily_data.pivot_table(
        index="date", columns="permno", values="prc", aggfunc="last"
    ).sort_index()

    all_dates = ret_wide.index
    all_permnos = ret_wide.columns.tolist()
    n_stocks = len(all_permnos)

    logger.info(f"Wide panel: {len(all_dates)} dates × {n_stocks} stocks")

    # Pre-compute EWMA volatility (annualized) for all stocks at all dates
    # Using span=63 EWMA variance
    logger.info("Computing EWMA volatility panel...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ewma_var = ret_wide.ewm(span=63, adjust=True).var()
    sigma_daily = np.sqrt(ewma_var)  # daily vol
    sigma_annual = sigma_daily * np.sqrt(252)  # annualized

    # Pre-compute log(1+ret) for cumulative return computation
    log1p_ret = np.log1p(ret_wide.fillna(0))

    # Pre-compute rolling cumulative returns using rolling sum of log returns
    logger.info("Computing rolling cumulative returns...")
    cum_ret_3m = np.expm1(log1p_ret.rolling(63, min_periods=50).sum())
    cum_ret_6m = np.expm1(log1p_ret.rolling(126, min_periods=100).sum())
    cum_ret_12m = np.expm1(log1p_ret.rolling(252, min_periods=200).sum())

    # Pre-compute EMA prices for MACD signals
    logger.info("Computing EMA price panels for MACD...")
    ema_panels = {}
    for fast, slow in MACD_SPANS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ema_fast = prc_wide.ewm(span=fast, adjust=True).mean()
            ema_slow = prc_wide.ewm(span=slow, adjust=True).mean()
        ema_panels[(fast, slow)] = (ema_fast, ema_slow)

    # Build feature panel for each rebalance date
    feature_panel = {}

    for tau_m in rebalance_dates:
        if tau_m not in all_dates:
            # Find nearest available date
            available = all_dates[all_dates <= tau_m]
            if len(available) == 0:
                continue
            tau_m_idx = all_dates.get_loc(available[-1])
        else:
            tau_m_idx = all_dates.get_loc(tau_m)

        # Get sigma at this date
        sigma_ann_t = sigma_annual.iloc[tau_m_idx]  # Series indexed by permno
        sigma_daily_t = sigma_daily.iloc[tau_m_idx]

        # Raw cumulative returns at tau_m
        r3 = cum_ret_3m.iloc[tau_m_idx]
        r6 = cum_ret_6m.iloc[tau_m_idx]
        r12 = cum_ret_12m.iloc[tau_m_idx]

        # Normalized returns
        def norm_ret(cum_r: pd.Series, horizon: int) -> pd.Series:
            sigma_d = sigma_ann_t / np.sqrt(252)
            expected_vol = sigma_d * np.sqrt(horizon)
            return cum_r / expected_vol.replace(0, np.nan)

        nr3 = norm_ret(r3, 63)
        nr6 = norm_ret(r6, 126)
        nr12 = norm_ret(r12, 252)

        # MACD signals at current and lagged dates
        macd_features = {}
        for fast, slow in MACD_SPANS:
            ema_fast, ema_slow = ema_panels[(fast, slow)]
            macd_diff = ema_fast - ema_slow  # shape: (dates, permnos)

            # Current price for normalization
            prc_t = prc_wide.iloc[tau_m_idx]
            normalizer = prc_t * sigma_daily_t
            normalizer = normalizer.replace(0, np.nan)

            for lag_name, lag_days in MACD_LAGS.items():
                lag_idx = tau_m_idx - lag_days
                if lag_idx < 0:
                    macd_features[f"macd_{fast}_{slow}_{lag_name}"] = pd.Series(
                        np.nan, index=sigma_ann_t.index
                    )
                else:
                    macd_val = macd_diff.iloc[lag_idx] / normalizer
                    macd_features[f"macd_{fast}_{slow}_{lag_name}"] = macd_val

        # Baz composite: mean of phi(MACD_current) across 3 span pairs
        baz_signals = []
        for fast, slow in MACD_SPANS:
            macd_curr = macd_features[f"macd_{fast}_{slow}_current"]
            phi_macd = 2.0 / (1.0 + np.exp(-macd_curr.clip(-20, 20))) - 1.0
            baz_signals.append(phi_macd)

        baz_composite = pd.concat(baz_signals, axis=1).mean(axis=1)

        # Assemble feature DataFrame
        feat_dict = {
            "ret_3m": r3,
            "ret_6m": r6,
            "ret_12m": r12,
            "norm_ret_3m": nr3,
            "norm_ret_6m": nr6,
            "norm_ret_12m": nr12,
            "baz_composite": baz_composite,
        }
        feat_dict.update(macd_features)

        feat_df = pd.DataFrame(feat_dict, index=sigma_ann_t.index)
        feat_df = feat_df[FEATURE_NAMES]  # ensure correct column order

        feature_panel[tau_m] = feat_df

    logger.info(f"Feature panel built for {len(feature_panel)} rebalance dates")

    if cache_path:
        cache_path.parent.mkdir(exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(feature_panel, f)
        logger.info(f"Saved feature panel to {cache_path}")

    return feature_panel


def build_feature_matrix_from_panel(
    feature_panel: Dict[pd.Timestamp, pd.DataFrame],
    rebalance_date: pd.Timestamp,
    eligible_permnos: pd.Series,
) -> pd.DataFrame:
    """
    Retrieve pre-computed feature matrix for eligible stocks at a rebalance date.

    Parameters
    ----------
    feature_panel : dict
        Pre-computed feature panel from build_feature_panel().
    rebalance_date : pd.Timestamp
        The rebalance date tau_m.
    eligible_permnos : pd.Series
        Series of eligible permno values.

    Returns
    -------
    pd.DataFrame
        Feature matrix with shape (n_eligible, 22), indexed by permno.
    """
    if rebalance_date not in feature_panel:
        return pd.DataFrame(columns=FEATURE_NAMES)

    feat_df = feature_panel[rebalance_date]

    # Filter to eligible stocks
    eligible_set = set(eligible_permnos.tolist())
    available = [p for p in eligible_set if p in feat_df.index]
    if not available:
        return pd.DataFrame(columns=FEATURE_NAMES)

    feat_df = feat_df.loc[available].copy()

    # Drop stocks with too many NaN features (require at least 18/22 valid)
    valid_mask = feat_df.notna().sum(axis=1) >= 18
    feat_df = feat_df[valid_mask]

    # Drop stocks with NaN in critical features
    critical_features = ["ret_3m", "ret_6m", "ret_12m", "baz_composite"]
    complete_mask = feat_df[critical_features].notna().all(axis=1)
    feat_df = feat_df[complete_mask]

    # Fill remaining NaN with cross-sectional median
    for col in feat_df.columns:
        if feat_df[col].isna().any():
            med = feat_df[col].median()
            feat_df[col] = feat_df[col].fillna(med if not np.isnan(med) else 0.0)

    return feat_df


def build_vol_panel(
    daily_data: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    span: int = 63,
    cache_path: Optional[Path] = None,
) -> Dict[pd.Timestamp, pd.Series]:
    """
    Pre-compute annualized EWMA volatility for all stocks at all rebalance dates.

    Parameters
    ----------
    daily_data : pd.DataFrame
        Full daily panel.
    rebalance_dates : pd.DatetimeIndex
        Monthly rebalance dates.
    span : int
        EWMA span for volatility estimation.
    cache_path : Path, optional
        Cache path for the vol panel.

    Returns
    -------
    dict
        Mapping from rebalance_date -> pd.Series of annualized vol indexed by permno.
    """
    import pickle

    if cache_path and cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    ret_wide = daily_data.pivot_table(
        index="date", columns="permno", values="ret", aggfunc="last"
    ).sort_index()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ewma_var = ret_wide.ewm(span=span, adjust=True).var()
    sigma_annual = np.sqrt(ewma_var) * np.sqrt(252)

    all_dates = ret_wide.index
    vol_panel = {}

    for tau_m in rebalance_dates:
        available = all_dates[all_dates <= tau_m]
        if len(available) == 0:
            continue
        idx = all_dates.get_loc(available[-1])
        vol_panel[tau_m] = sigma_annual.iloc[idx].dropna()

    if cache_path:
        cache_path.parent.mkdir(exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(vol_panel, f)

    return vol_panel
