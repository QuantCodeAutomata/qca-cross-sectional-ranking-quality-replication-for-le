"""
Experiment 1: Cross-Sectional Ranking Quality Replication

Tests whether pairwise and listwise LTR models produce superior monthly
cross-sectional stock rankings vs. heuristic and regress-then-rank benchmarks.

Metrics: Kendall's Tau, NDCG@100 (long side), NDCG@100 (short side)

Expected qualitative results (from paper):
- Random: Tau ~0.000, NDCG_long ~0.549, NDCG_short ~0.552
- JT: Tau ~0.016, NDCG_long ~0.556, NDCG_short ~0.558
- Baz: Tau ~0.013, NDCG_long ~0.554, NDCG_short ~0.556
- MLP: Tau ~0.008, NDCG_long ~0.549, NDCG_short ~0.552
- RankNet: Tau ~0.032, NDCG_long ~0.565, NDCG_short ~0.567
- LambdaMART: Tau ~0.032, NDCG_long ~0.578, NDCG_short ~0.585
- ListNet: Tau ~0.033, NDCG_long ~0.576, NDCG_short ~0.582
- ListMLE: Tau ~0.020, NDCG_long ~0.565, NDCG_short ~0.567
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

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import load_crsp_data, build_monthly_rebalance_calendar
from src.pipeline import run_walk_forward_pipeline
from src.metrics import aggregate_monthly_metrics, compute_monthly_metrics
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
    "Random":     {"kendall_tau": 0.000, "ndcg_long": 0.549, "ndcg_short": 0.552},
    "JT":         {"kendall_tau": 0.016, "ndcg_long": 0.556, "ndcg_short": 0.558},
    "Baz":        {"kendall_tau": 0.013, "ndcg_long": 0.554, "ndcg_short": 0.556},
    "MLP":        {"kendall_tau": 0.008, "ndcg_long": 0.549, "ndcg_short": 0.552},
    "RankNet":    {"kendall_tau": 0.032, "ndcg_long": 0.565, "ndcg_short": 0.567},
    "LambdaMART": {"kendall_tau": 0.032, "ndcg_long": 0.578, "ndcg_short": 0.585},
    "ListNet":    {"kendall_tau": 0.033, "ndcg_long": 0.576, "ndcg_short": 0.582},
    "ListMLE":    {"kendall_tau": 0.020, "ndcg_long": 0.565, "ndcg_short": 0.567},
}


def run_exp1(
    n_tuning_trials: int = 3,
    use_synthetic: bool = True,
    scores_cache: bool = True,
) -> pd.DataFrame:
    """
    Run Experiment 1: Cross-sectional ranking quality evaluation.

    Parameters
    ----------
    n_tuning_trials : int
        Number of hyperparameter tuning trials per model per block.
    use_synthetic : bool
        Use synthetic data if CRSP unavailable.
    scores_cache : bool
        Cache model scores to disk.

    Returns
    -------
    pd.DataFrame
        Summary table of ranking metrics per model.
    """
    logger.info("=" * 60)
    logger.info("EXP 1: Cross-Sectional Ranking Quality")
    logger.info("=" * 60)

    # Load data
    logger.info("Loading CRSP data...")
    daily_data = load_crsp_data(use_synthetic=use_synthetic)

    # Build rebalance calendar
    rebalance_dates = build_monthly_rebalance_calendar(daily_data)
    logger.info(f"Rebalance dates: {len(rebalance_dates)} months "
                f"({rebalance_dates[0].date()} to {rebalance_dates[-1].date()})")

    # Run walk-forward pipeline
    cache_path = RESULTS_DIR / "scores_cache.pkl" if scores_cache else None
    pipeline_results = run_walk_forward_pipeline(
        daily_data=daily_data,
        rebalance_dates=rebalance_dates,
        model_names=ALL_MODEL_NAMES,
        n_tuning_trials=n_tuning_trials,
        save_scores=scores_cache,
        scores_cache_path=cache_path,
    )

    # Aggregate ranking metrics
    summary_records = []
    for model_name in ALL_MODEL_NAMES:
        if model_name not in pipeline_results:
            continue

        monthly_metrics = pipeline_results[model_name]["ranking_metrics"]
        if not monthly_metrics:
            logger.warning(f"No metrics for {model_name}")
            continue

        avg_metrics = aggregate_monthly_metrics(monthly_metrics)
        n_months = len(monthly_metrics)

        record = {
            "Model": model_name,
            "Kendall_Tau": avg_metrics["kendall_tau"],
            "NDCG_Long@100": avg_metrics["ndcg_long"],
            "NDCG_Short@100": avg_metrics["ndcg_short"],
            "N_Months": n_months,
        }

        # Add paper values for comparison
        if model_name in PAPER_VALUES:
            pv = PAPER_VALUES[model_name]
            record["Paper_Tau"] = pv["kendall_tau"]
            record["Paper_NDCG_Long"] = pv["ndcg_long"]
            record["Paper_NDCG_Short"] = pv["ndcg_short"]

        summary_records.append(record)

    summary_df = pd.DataFrame(summary_records)

    # Save results
    _save_results(summary_df, pipeline_results)

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("RANKING QUALITY RESULTS")
    logger.info("=" * 60)
    print(summary_df.to_string(index=False, float_format="{:.4f}".format))

    return summary_df


def _save_results(
    summary_df: pd.DataFrame,
    pipeline_results: dict,
) -> None:
    """Save experiment results to disk."""

    # Save summary table
    summary_df.to_csv(RESULTS_DIR / "exp1_ranking_quality.csv", index=False)
    logger.info(f"Saved ranking quality table to {RESULTS_DIR / 'exp1_ranking_quality.csv'}")

    # Plot 1: Ranking metrics comparison bar chart
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Exp 1: Cross-Sectional Ranking Quality\n(Out-of-Sample, NYSE 1995-2019)",
                 fontsize=12, fontweight="bold")

    metrics_to_plot = [
        ("Kendall_Tau", "Kendall's Tau", "tab:blue"),
        ("NDCG_Long@100", "NDCG@100 (Long Side)", "tab:green"),
        ("NDCG_Short@100", "NDCG@100 (Short Side)", "tab:red"),
    ]

    model_order = ALL_MODEL_NAMES
    colors = {
        "Random": "lightgray", "JT": "steelblue", "Baz": "steelblue",
        "MLP": "steelblue", "RankNet": "darkorange", "LambdaMART": "darkorange",
        "ListNet": "darkorange", "ListMLE": "darkorange"
    }

    for ax, (col, title, color) in zip(axes, metrics_to_plot):
        if col not in summary_df.columns:
            continue

        plot_df = summary_df.set_index("Model").reindex(model_order)
        bar_colors = [colors.get(m, "steelblue") for m in model_order]

        bars = ax.bar(
            range(len(model_order)),
            plot_df[col].values,
            color=bar_colors,
            edgecolor="black",
            linewidth=0.5,
        )

        # Add paper values as horizontal lines if available
        paper_col = col.replace("Kendall_Tau", "Paper_Tau").replace(
            "NDCG_Long@100", "Paper_NDCG_Long"
        ).replace("NDCG_Short@100", "Paper_NDCG_Short")

        ax.set_xticks(range(len(model_order)))
        ax.set_xticklabels(model_order, rotation=45, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(col)
        ax.grid(axis="y", alpha=0.3)

        # Add value labels on bars
        for bar, val in zip(bars, plot_df[col].values):
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.001,
                    f"{val:.3f}",
                    ha="center", va="bottom", fontsize=7
                )

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp1_ranking_quality.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved ranking quality plot to {RESULTS_DIR / 'exp1_ranking_quality.png'}")

    # Plot 2: Monthly Kendall's Tau time series for LTR models
    fig, ax = plt.subplots(figsize=(14, 5))
    ltr_models = ["JT", "Baz", "RankNet", "LambdaMART", "ListNet", "ListMLE"]
    line_styles = ["-", "--", "-", "-", "-", "--"]
    line_colors = ["steelblue", "steelblue", "darkorange", "red", "green", "purple"]

    for model_name, ls, lc in zip(ltr_models, line_styles, line_colors):
        if model_name not in pipeline_results:
            continue
        metrics_list = pipeline_results[model_name]["ranking_metrics"]
        if not metrics_list:
            continue

        metrics_df = pd.DataFrame(metrics_list).set_index("date").sort_index()
        if "kendall_tau" in metrics_df.columns:
            rolling_tau = metrics_df["kendall_tau"].rolling(12, min_periods=3).mean()
            ax.plot(rolling_tau.index, rolling_tau.values,
                    label=model_name, linestyle=ls, color=lc, linewidth=1.5)

    ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
    ax.set_title("Monthly Kendall's Tau (12-month rolling average)", fontsize=11)
    ax.set_xlabel("Date")
    ax.set_ylabel("Kendall's Tau")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp1_kendall_tau_timeseries.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved Kendall's Tau time series plot")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Exp 1: Ranking Quality")
    parser.add_argument("--trials", type=int, default=20, help="Hyperparameter tuning trials")
    parser.add_argument("--synthetic", action="store_true", default=True,
                        help="Use synthetic data")
    parser.add_argument("--no-cache", action="store_true", help="Disable score caching")
    args = parser.parse_args()

    results = run_exp1(
        n_tuning_trials=args.trials,
        use_synthetic=args.synthetic,
        scores_cache=not args.no_cache,
    )
    print("\nFinal Results:")
    print(results.to_string(index=False, float_format="{:.4f}".format))
