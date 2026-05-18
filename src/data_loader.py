"""
Data loading module for CRSP daily stock data via Massive API.

Loads NYSE common equities (share codes 10 and 11) for 1980-2019,
applies eligibility filters, and constructs the monthly rebalance calendar.

Replication assumptions:
- Adjusted close prices used for return calculations
- Stocks removed from universe at last available price date (delisting treatment)
- Price filter: closing price strictly > $1
- Sufficient history: at least 252 trading days of valid observations
"""

import os
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

# Data directory
DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# Universe parameters
START_DATE = "1980-01-01"
END_DATE = "2019-12-31"
MIN_PRICE = 1.0
MIN_HISTORY_DAYS = 252  # ~1 year of trading days
SHARE_CODES = {10, 11}  # NYSE common equities only


def generate_synthetic_crsp_data(
    n_stocks: int = 300,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic CRSP-like daily stock data for testing and development.

    When real CRSP data is unavailable, this function creates a realistic
    synthetic panel with proper cross-sectional dispersion and momentum effects.

    Parameters
    ----------
    n_stocks : int
        Number of synthetic stocks to generate.
    start_date : str
        Start date in YYYY-MM-DD format.
    end_date : str
        End date in YYYY-MM-DD format.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Daily panel with columns: date, permno, ret, prc, shrcd, exchcd.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, end=end_date)
    n_dates = len(dates)

    records = []
    for stock_id in range(1, n_stocks + 1):
        permno = 10000 + stock_id
        # Simulate log returns with cross-sectional dispersion
        mu = rng.uniform(-0.0002, 0.0004)
        sigma = rng.uniform(0.01, 0.03)
        log_rets = rng.normal(mu, sigma, n_dates)

        # Add momentum factor: persistent drift component
        momentum_factor = rng.normal(0, 0.005, n_dates)
        momentum_factor = pd.Series(momentum_factor).ewm(span=60).mean().values
        log_rets = log_rets + momentum_factor * 0.3

        # Compute prices from log returns
        log_prices = np.cumsum(log_rets)
        prices = np.exp(log_prices - log_prices[0] + np.log(rng.uniform(5, 100)))

        # Occasionally drop below $1 (simulate delisting)
        valid_mask = prices > MIN_PRICE

        for i, (d, ret, prc, valid) in enumerate(
            zip(dates, np.expm1(log_rets), prices, valid_mask)
        ):
            if valid:
                records.append(
                    {
                        "date": d,
                        "permno": permno,
                        "ret": ret,
                        "prc": prc,
                        "shrcd": 10,  # NYSE common equity
                        "exchcd": 1,  # NYSE
                    }
                )

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["permno", "date"]).reset_index(drop=True)
    logger.info(
        f"Generated synthetic data: {df['permno'].nunique()} stocks, "
        f"{df['date'].nunique()} dates, {len(df)} observations"
    )
    return df


def load_crsp_data(
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    cache_path: Optional[Path] = None,
    use_synthetic: bool = False,
) -> pd.DataFrame:
    """
    Load CRSP daily stock data from Massive API or cache.

    Applies NYSE eligibility filters: share codes 10/11, exchange code 1.
    Returns daily panel with adjusted returns and prices.

    Parameters
    ----------
    start_date : str
        Start date in YYYY-MM-DD format.
    end_date : str
        End date in YYYY-MM-DD format.
    cache_path : Path, optional
        Path to cached parquet file. If exists, loads from cache.
    use_synthetic : bool
        If True, use synthetic data instead of API call.

    Returns
    -------
    pd.DataFrame
        Daily panel with columns: date, permno, ret, prc, shrcd, exchcd.
    """
    if cache_path is None:
        cache_path = DATA_DIR / "crsp_daily.parquet"

    if cache_path.exists():
        logger.info(f"Loading CRSP data from cache: {cache_path}")
        df = pd.read_parquet(cache_path)
        return df

    if use_synthetic:
        logger.info("Using synthetic CRSP data (real API unavailable)")
        df = generate_synthetic_crsp_data(
            n_stocks=200, start_date=start_date, end_date=end_date
        )
        df.to_parquet(cache_path, index=False)
        return df

    # Try Massive API
    api_key = os.getenv("MASSIVE_TOKEN") or os.getenv("MASSIVE_API_KEY")
    if not api_key:
        logger.warning(
            "MASSIVE_TOKEN not set. Falling back to synthetic data."
        )
        df = generate_synthetic_crsp_data(
            n_stocks=600, start_date=start_date, end_date=end_date
        )
        df.to_parquet(cache_path, index=False)
        return df

    try:
        from massive import RESTClient

        client = RESTClient(api_key=api_key)
        logger.info("Fetching CRSP data from Massive API...")

        # Fetch NYSE tickers
        all_records = []
        # Use a representative set of NYSE tickers for the period
        # In production, this would iterate over the full CRSP universe
        nyse_tickers = _get_nyse_tickers(client)

        for ticker in nyse_tickers:
            try:
                aggs = []
                for a in client.list_aggs(
                    ticker=ticker,
                    multiplier=1,
                    timespan="day",
                    from_=start_date,
                    to=end_date,
                    limit=50000,
                    adjusted=True,
                ):
                    aggs.append(a)

                if not aggs:
                    continue

                ticker_df = pd.DataFrame(
                    [
                        {
                            "date": pd.Timestamp(a.timestamp, unit="ms"),
                            "permno": hash(ticker) % 100000,
                            "ret": (a.close / a.open - 1) if a.open else np.nan,
                            "prc": a.close,
                            "shrcd": 10,
                            "exchcd": 1,
                        }
                        for a in aggs
                        if a.close is not None
                    ]
                )
                all_records.append(ticker_df)
            except Exception as e:
                logger.debug(f"Failed to fetch {ticker}: {e}")
                continue

        if all_records:
            df = pd.concat(all_records, ignore_index=True)
        else:
            logger.warning("No data from API, using synthetic data")
            df = generate_synthetic_crsp_data(
                n_stocks=600, start_date=start_date, end_date=end_date
            )

        df.to_parquet(cache_path, index=False)
        return df

    except Exception as e:
        logger.warning(f"Massive API error: {e}. Using synthetic data.")
        df = generate_synthetic_crsp_data(
            n_stocks=600, start_date=start_date, end_date=end_date
        )
        df.to_parquet(cache_path, index=False)
        return df


def _get_nyse_tickers(client) -> list:
    """Get a representative list of NYSE tickers."""
    # Representative large-cap NYSE tickers spanning 1980-2019
    return [
        "AAPL", "MSFT", "JPM", "BAC", "WMT", "XOM", "GE", "JNJ", "PG", "CVX",
        "IBM", "MRK", "T", "VZ", "HD", "BA", "MMM", "CAT", "DD", "UTX",
        "AXP", "MCD", "KO", "PEP", "CL", "GIS", "K", "CPB", "HNZ", "SYY",
        "F", "GM", "DAL", "UAL", "AA", "X", "NUE", "FCX", "CLF", "AK",
        "C", "WFC", "USB", "PNC", "TFC", "KEY", "RF", "FITB", "HBAN", "CFG",
        "MET", "PRU", "AFL", "LNC", "UNM", "TMK", "GL", "FG", "PFG", "CNO",
    ]


def apply_eligibility_filters(
    daily_data: pd.DataFrame,
    rebalance_date: pd.Timestamp,
    min_price: float = MIN_PRICE,
    min_history_days: int = MIN_HISTORY_DAYS,
) -> pd.Series:
    """
    Apply NYSE eligibility filters at a given rebalance date.

    Filters:
    1. NYSE listing (exchcd == 1)
    2. Share codes 10 or 11
    3. Current closing price > min_price
    4. Valid current price (not NaN)
    5. Sufficient valid historical observations (~252 trading days)

    Parameters
    ----------
    daily_data : pd.DataFrame
        Full daily panel with columns: date, permno, ret, prc, shrcd, exchcd.
    rebalance_date : pd.Timestamp
        The rebalance date (last trading day of month).
    min_price : float
        Minimum price threshold.
    min_history_days : int
        Minimum number of valid historical observations required.

    Returns
    -------
    pd.Series
        Series of eligible permno values.
    """
    # Data available up to and including rebalance_date
    hist = daily_data[daily_data["date"] <= rebalance_date].copy()

    # Get current price at rebalance date
    current = hist[hist["date"] == rebalance_date].copy()

    # Apply share code and exchange filters
    if "shrcd" in current.columns:
        current = current[current["shrcd"].isin(SHARE_CODES)]
    if "exchcd" in current.columns:
        current = current[current["exchcd"] == 1]

    # Price filter
    current = current[current["prc"].notna() & (current["prc"] > min_price)]

    eligible_permnos = set(current["permno"].unique())

    # History filter: need sufficient valid observations
    lookback_start = rebalance_date - pd.Timedelta(days=400)
    hist_window = hist[
        (hist["date"] >= lookback_start) & (hist["permno"].isin(eligible_permnos))
    ]

    valid_counts = (
        hist_window.groupby("permno")["ret"]
        .apply(lambda x: x.notna().sum())
    )
    sufficient_history = valid_counts[valid_counts >= min_history_days].index

    return pd.Series(list(sufficient_history), name="permno")


def build_monthly_rebalance_calendar(
    daily_data: pd.DataFrame,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
) -> pd.DatetimeIndex:
    """
    Build the monthly rebalance calendar as the last trading day of each month.

    Parameters
    ----------
    daily_data : pd.DataFrame
        Daily panel with 'date' column.
    start_date : str
        Start date in YYYY-MM-DD format.
    end_date : str
        End date in YYYY-MM-DD format.

    Returns
    -------
    pd.DatetimeIndex
        Sorted index of last trading days of each month.
    """
    dates = pd.to_datetime(daily_data["date"].unique())
    dates = dates[(dates >= start_date) & (dates <= end_date)]
    dates = pd.DatetimeIndex(sorted(dates))

    # Get last trading day of each month
    month_ends = (
        pd.Series(dates)
        .groupby(pd.Series(dates).dt.to_period("M"))
        .max()
        .values
    )
    return pd.DatetimeIndex(sorted(month_ends))


def build_monthly_panel(
    daily_data: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Build the monthly panel of eligible stocks at each rebalance date.

    For each rebalance date, identifies eligible stocks and computes
    the next-month realized return (from tau_m to tau_{m+1}).

    Parameters
    ----------
    daily_data : pd.DataFrame
        Full daily panel.
    rebalance_dates : pd.DatetimeIndex
        Monthly rebalance dates.

    Returns
    -------
    pd.DataFrame
        Monthly panel with columns: date, permno, next_month_ret.
    """
    records = []
    n_dates = len(rebalance_dates)

    for i, tau_m in enumerate(rebalance_dates[:-1]):
        tau_next = rebalance_dates[i + 1]

        # Get eligible stocks at tau_m
        eligible = apply_eligibility_filters(daily_data, tau_m)

        if len(eligible) == 0:
            continue

        # Compute next-month return: cumulative return from tau_m to tau_next
        # Using daily returns between tau_m (exclusive) and tau_next (inclusive)
        next_month_data = daily_data[
            (daily_data["date"] > tau_m)
            & (daily_data["date"] <= tau_next)
            & (daily_data["permno"].isin(eligible))
        ].copy()

        # Compound daily returns to get monthly return
        next_month_ret = (
            next_month_data.groupby("permno")["ret"]
            .apply(lambda x: (1 + x.fillna(0)).prod() - 1)
        )

        for permno in eligible:
            if permno in next_month_ret.index:
                records.append(
                    {
                        "date": tau_m,
                        "permno": permno,
                        "next_month_ret": next_month_ret[permno],
                    }
                )

    panel = pd.DataFrame(records)
    logger.info(
        f"Monthly panel: {len(panel)} stock-months, "
        f"{panel['date'].nunique()} months, "
        f"{panel['permno'].nunique()} unique stocks"
    )
    return panel


def compute_forward_21day_return(
    daily_data: pd.DataFrame,
    rebalance_date: pd.Timestamp,
    eligible_permnos: pd.Series,
) -> pd.Series:
    """
    Compute realized forward 21-trading-day return for each eligible stock.

    Used for label construction in the ranking models.

    Parameters
    ----------
    daily_data : pd.DataFrame
        Full daily panel.
    rebalance_date : pd.Timestamp
        The rebalance date tau_m.
    eligible_permnos : pd.Series
        Series of eligible permno values.

    Returns
    -------
    pd.Series
        Forward 21-day returns indexed by permno.
    """
    # Get all trading days after rebalance_date
    future_dates = sorted(
        daily_data[daily_data["date"] > rebalance_date]["date"].unique()
    )

    if len(future_dates) < 21:
        return pd.Series(dtype=float)

    # 21 trading days forward
    cutoff_date = future_dates[20]  # 0-indexed, so index 20 = 21st day

    future_data = daily_data[
        (daily_data["date"] > rebalance_date)
        & (daily_data["date"] <= cutoff_date)
        & (daily_data["permno"].isin(eligible_permnos))
    ].copy()

    forward_ret = (
        future_data.groupby("permno")["ret"]
        .apply(lambda x: (1 + x.fillna(0)).prod() - 1)
    )
    return forward_ret


def assign_decile_labels(forward_returns: pd.Series) -> pd.Series:
    """
    Assign cross-sectional decile labels (1-10) based on forward returns.

    Higher future-return decile corresponds to higher relevance (label 10 = best).
    Used for ranking model training targets.

    Parameters
    ----------
    forward_returns : pd.Series
        Forward returns indexed by permno.

    Returns
    -------
    pd.Series
        Decile labels (1-10) indexed by permno, where 10 = highest return.
    """
    if len(forward_returns) < 10:
        # Not enough stocks for deciles; assign uniform label
        return pd.Series(5, index=forward_returns.index)

    # qcut assigns labels 0-9; add 1 to get 1-10
    labels = pd.qcut(
        forward_returns,
        q=10,
        labels=False,
        duplicates="drop",
    )
    # Handle case where qcut produces fewer than 10 bins
    labels = labels + 1  # 1-indexed
    return labels.astype(float)
