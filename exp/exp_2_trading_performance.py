"""
Experiment 2: Out-of-Sample Long-Short Trading Performance

Tests whether monthly cross-sectional momentum portfolios built from LTR model
rankings outperform random, heuristic, and regress-then-rank benchmarks.

Portfolio: 100-long / 100-short, inverse-volatility scaled to 15% target vol.

Expected qualitative results (from paper):
- Random: return 0.024, vol 0.156, Sharpe 0.155
- JT: return 0.092, vol 0.167, Sharpe 0.551
- Baz: return 0.112, vol 0.161, Sharpe 0.696
- MLP: return 0.044, vol 0.165, Sharpe 0.265
- RankNet: return 0.243, vol 0.162, Sharpe 1.502
- LambdaMART: return 0.359, vol 0.166, Sharpe 2.156
- ListNet: return 0.306, vol 0.155, Sharpe 1.970
- ListMLE: return 0.260, vol 0.162, Sharpe 1.611
"""

import sys
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import load_crsp_data, build_monthly_rebalance_calendar
from src.pipeline import run_walk_forward_pipeline
from src.portfolio import compute_strategy_returns
from src.metrics import compute_performance_metrics
from src.models import ALL_MODEL_NAMES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Paper's reported values for comparison
PAPER_VALUES = {
    "Random":     {"ann_return": 0.024, "ann_vol": 0.156, "sharpe": 0.155},
    "JT":         {"ann_return": 0.092, "ann_vol": 0.167, "sharpe": 0.551},
    "Baz":        {"ann_return": 0.112, "ann_vol": 0.161, "sharpe": 0.696},
    "MLP":        {"ann_return": 0.044, "ann_vol": 0.165, "sharpe": 0.265},
    "RankNet":    {"ann_return": 0.243, "ann_vol": 0.162, "sharpe": 1.502},
    "LambdaMART": {"ann_return": 0.359, "ann_vol": 0.166, "sharpe": 2.156},
    "ListNet":    {"ann_return": 0.306, "ann_vol": 0.155, "sharpe": 1.970},
    "ListMLE":    {"ann_return": 0.260, "ann_vol": 0.162, "sharpe": 1.611},
}


def run_exp2(
    n_tuning_trials: int = 3,
    use_synthetic: bool = True,
    scores_cache: bool = True,
) -> pd.DataFrame:
    """
    Run Experiment 2: Long-short trading performance evaluation.

    Parameters
    ----------
    n_tuning_trials : int
        Number of hyperparameter tuning trials.
    use_synthetic : bool
        Use synthetic data if CRSP unavailable.
    scores_cache : bool
        Cache model scores to disk.

    Returns
    -------
    pd.DataFrame
        Summary performance table per model.
    """
    logger.info("=" * 60)
    logger.info("EXP 2: Long-Short Trading Performance")
    logger.info("=" * 60)

    # Load data
    logger.info("Loading CRSP data...")
    daily_data = load_crsp_data(use_synthetic=use_synthetic)

    # Build rebalance calendar
    rebalance_dates = build_monthly_rebalance_calendar(daily_data)
    logger.info(f"Rebalance dates: {len(rebalance_dates)} months")

    # Run walk-forward pipeline (reuse cached scores if available)
    cache_path = RESULTS_DIR / "scores_cache.pkl" if scores_cache else None
    pipeline_results = run_walk_forward_pipeline(
        daily_data=daily_data,
        rebalance_dates=rebalance_dates,
        model_names=ALL_MODEL_NAMES,
        n_tuning_trials=n_tuning_trials,
        save_scores=scores_cache,
        scores_cache_path=cache_path,
    )

    # Compute strategy returns and performance metrics
    all_strategy_rets = {}
    summary_records = []

    for model_name in ALL_MODEL_NAMES:
        if model_name not in pipeline_results:
            continue

        model_data = pipeline_results[model_name]
        monthly_scores = model_data["monthly_scores"]
        monthly_vols = model_data["monthly_vols"]
        monthly_realized_rets = model_data["monthly_realized_rets"]

        if not monthly_scores:
            logger.warning(f"No scores for {model_name}")
            continue

        # Compute strategy returns
        strategy_rets = compute_strategy_returns(
            monthly_scores=monthly_scores,
            monthly_vols=monthly_vols,
            monthly_realized_rets=monthly_realized_rets,
            n_long=100,
            n_short=100,
            sigma_tgt=0.15,
        )

        all_strategy_rets[model_name] = strategy_rets

        # Compute performance metrics
        perf = compute_performance_metrics(strategy_rets)

        record = {
            "Model": model_name,
            "Ann_Return": perf.get("ann_return", np.nan),
            "Ann_Vol": perf.get("ann_vol", np.nan),
            "Sharpe": perf.get("sharpe", np.nan),
            "Sortino": perf.get("sortino", np.nan),
            "Max_DD": perf.get("max_drawdown", np.nan),
            "Calmar": perf.get("calmar", np.nan),
            "Pct_Positive": perf.get("pct_positive", np.nan),
            "N_Months": perf.get("n_months", 0),
        }

        # Add paper values
        if model_name in PAPER_VALUES:
            pv = PAPER_VALUES[model_name]
            record["Paper_Return"] = pv["ann_return"]
            record["Paper_Vol"] = pv["ann_vol"]
            record["Paper_Sharpe"] = pv["sharpe"]

        summary_records.append(record)

        logger.info(
            f"  {model_name}: Return={record['Ann_Return']:.3f}, "
            f"Vol={record['Ann_Vol']:.3f}, Sharpe={record['Sharpe']:.3f}"
        )

    summary_df = pd.DataFrame(summary_records)

    # Save results
    _save_results(summary_df, all_strategy_rets)

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("TRADING PERFORMANCE RESULTS")
    logger.info("=" * 60)
    print(summary_df.to_string(index=False, float_format="{:.4f}".format))

    return summary_df


def _save_results(
    summary_df: pd.DataFrame,
    all_strategy_rets: dict,
) -> None:
    """Save experiment 2 results."""

    # Save summary table
    summary_df.to_csv(RESULTS_DIR / "exp2_trading_performance.csv", index=False)
    logger.info("Saved trading performance table")

    # Save strategy returns
    if all_strategy_rets:
        rets_df = pd.DataFrame(all_strategy_rets)
        rets_df.to_csv(RESULTS_DIR / "exp2_strategy_returns.csv")

    # Plot 1: Cumulative return curves
    fig, ax = plt.subplots(figsize=(14, 7))

    model_styles = {
        "Random": ("lightgray", "-", 1.0),
        "JT": ("steelblue", "--", 1.5),
        "Baz": ("royalblue", "-.", 1.5),
        "MLP": ("cornflowerblue", ":", 1.5),
        "RankNet": ("darkorange", "-", 2.0),
        "LambdaMART": ("red", "-", 2.5),
        "ListNet": ("green", "-", 2.0),
        "ListMLE": ("purple", "--", 2.0),
    }

    for model_name in ALL_MODEL_NAMES:
        if model_name not in all_strategy_rets:
            continue

        rets = all_strategy_rets[model_name].dropna()
        if len(rets) == 0:
            continue

        cumret = (1 + rets).cumprod()
        color, ls, lw = model_styles.get(model_name, ("gray", "-", 1.0))
        ax.plot(cumret.index, cumret.values,
                label=model_name, color=color, linestyle=ls, linewidth=lw)

    ax.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    ax.set_title("Exp 2: Cumulative Returns of Long-Short Strategies\n"
                 "(NYSE 1995-2019, 100L/100S, 15% Target Vol)",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return (1 = initial)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp2_cumulative_returns.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved cumulative returns plot")

    # Plot 2: Performance metrics bar chart
    if len(summary_df) > 0:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle("Exp 2: Trading Performance Metrics", fontsize=12, fontweight="bold")

        metrics = [
            ("Ann_Return", "Annualized Return"),
            ("Ann_Vol", "Annualized Volatility"),
            ("Sharpe", "Sharpe Ratio"),
        ]

        bar_colors = {
            "Random": "lightgray", "JT": "steelblue", "Baz": "royalblue",
            "MLP": "cornflowerblue", "RankNet": "darkorange",
            "LambdaMART": "red", "ListNet": "green", "ListMLE": "purple"
        }

        for ax, (col, title) in zip(axes, metrics):
            if col not in summary_df.columns:
                continue

            plot_df = summary_df.set_index("Model").reindex(ALL_MODEL_NAMES)
            colors = [bar_colors.get(m, "gray") for m in ALL_MODEL_NAMES]

            bars = ax.bar(
                range(len(ALL_MODEL_NAMES)),
                plot_df[col].values,
                color=colors,
                edgecolor="black",
                linewidth=0.5,
            )

            ax.set_xticks(range(len(ALL_MODEL_NAMES)))
            ax.set_xticklabels(ALL_MODEL_NAMES, rotation=45, ha="right", fontsize=8)
            ax.set_title(title, fontsize=10)
            ax.grid(axis="y", alpha=0.3)

            for bar, val in zip(bars, plot_df[col].values):
                if not np.isnan(val):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005,
                        f"{val:.3f}",
                        ha="center", va="bottom", fontsize=7
                    )

        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "exp2_performance_metrics.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved performance metrics plot")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Exp 2: Trading Performance")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--synthetic", action="store_true", default=True)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    results = run_exp2(
        n_tuning_trials=args.trials,
        use_synthetic=args.synthetic,
        scores_cache=not args.no_cache,
    )
    print("\nFinal Results:")
    print(results.to_string(index=False, float_format="{:.4f}".format))
