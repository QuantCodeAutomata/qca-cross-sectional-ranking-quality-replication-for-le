"""
Experiment 3: Decile Monotonicity and Return-Spread Mechanism Test

Tests whether improved cross-sectional rankings from LTR models translate into
stronger monotonicity across score-sorted decile portfolios and larger
top-minus-bottom decile return spreads.

Expected qualitative results (from paper):
- Random: spread return 0.028, spread Sharpe 0.177
- JT: spread return 0.094, spread Sharpe 0.565
- Baz: spread return 0.107, spread Sharpe 0.664
- MLP: spread return 0.097, spread Sharpe 0.578
- RankNet: spread return 0.246, spread Sharpe 1.527
- LambdaMART: spread return 0.349, spread Sharpe 2.107
- ListNet: spread return 0.296, spread Sharpe 1.911
- ListMLE: spread return 0.244, spread Sharpe 1.530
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
from src.portfolio import compute_decile_returns_series
from src.metrics import compute_performance_metrics
from src.models import ALL_MODEL_NAMES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Paper's reported spread values
PAPER_SPREAD_VALUES = {
    "Random":     {"spread_return": 0.028, "spread_sharpe": 0.177},
    "JT":         {"spread_return": 0.094, "spread_sharpe": 0.565},
    "Baz":        {"spread_return": 0.107, "spread_sharpe": 0.664},
    "MLP":        {"spread_return": 0.097, "spread_sharpe": 0.578},
    "RankNet":    {"spread_return": 0.246, "spread_sharpe": 1.527},
    "LambdaMART": {"spread_return": 0.349, "spread_sharpe": 2.107},
    "ListNet":    {"spread_return": 0.296, "spread_sharpe": 1.911},
    "ListMLE":    {"spread_return": 0.244, "spread_sharpe": 1.530},
}


def run_exp3(
    n_tuning_trials: int = 3,
    use_synthetic: bool = True,
    scores_cache: bool = True,
) -> pd.DataFrame:
    """
    Run Experiment 3: Decile monotonicity and return-spread analysis.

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
        Summary table of decile spread metrics per model.
    """
    logger.info("=" * 60)
    logger.info("EXP 3: Decile Monotonicity and Return-Spread")
    logger.info("=" * 60)

    # Load data
    logger.info("Loading CRSP data...")
    daily_data = load_crsp_data(use_synthetic=use_synthetic)

    # Build rebalance calendar
    rebalance_dates = build_monthly_rebalance_calendar(daily_data)

    # Run walk-forward pipeline (reuse cached scores)
    cache_path = RESULTS_DIR / "scores_cache.pkl" if scores_cache else None
    pipeline_results = run_walk_forward_pipeline(
        daily_data=daily_data,
        rebalance_dates=rebalance_dates,
        model_names=ALL_MODEL_NAMES,
        n_tuning_trials=n_tuning_trials,
        save_scores=scores_cache,
        scores_cache_path=cache_path,
    )

    # Compute decile returns for each model
    all_decile_rets = {}
    summary_records = []
    decile_avg_returns = {}  # For monotonicity plot

    for model_name in ALL_MODEL_NAMES:
        if model_name not in pipeline_results:
            continue

        model_data = pipeline_results[model_name]
        monthly_scores = model_data["monthly_scores"]
        monthly_vols = model_data["monthly_vols"]
        monthly_realized_rets = model_data["monthly_realized_rets"]

        if not monthly_scores:
            continue

        # Compute decile returns
        decile_df = compute_decile_returns_series(
            monthly_scores=monthly_scores,
            monthly_vols=monthly_vols,
            monthly_realized_rets=monthly_realized_rets,
            n_deciles=10,
            sigma_tgt=0.15,
        )

        if len(decile_df) == 0:
            continue

        all_decile_rets[model_name] = decile_df

        # Compute spread portfolio metrics
        if "D10-D1" in decile_df.columns:
            spread_rets = decile_df["D10-D1"].dropna()
            spread_perf = compute_performance_metrics(spread_rets)

            record = {
                "Model": model_name,
                "Spread_Return": spread_perf.get("ann_return", np.nan),
                "Spread_Vol": spread_perf.get("ann_vol", np.nan),
                "Spread_Sharpe": spread_perf.get("sharpe", np.nan),
                "N_Months": spread_perf.get("n_months", 0),
            }

            # Add paper values
            if model_name in PAPER_SPREAD_VALUES:
                pv = PAPER_SPREAD_VALUES[model_name]
                record["Paper_Spread_Return"] = pv["spread_return"]
                record["Paper_Spread_Sharpe"] = pv["spread_sharpe"]

            summary_records.append(record)

            # Compute average decile returns for monotonicity analysis
            decile_cols = [f"D{d}" for d in range(1, 11)]
            avg_dec_rets = {}
            for col in decile_cols:
                if col in decile_df.columns:
                    perf = compute_performance_metrics(decile_df[col].dropna())
                    avg_dec_rets[col] = perf.get("ann_return", np.nan)
            decile_avg_returns[model_name] = avg_dec_rets

            logger.info(
                f"  {model_name}: Spread Return={record['Spread_Return']:.3f}, "
                f"Spread Sharpe={record['Spread_Sharpe']:.3f}"
            )

    summary_df = pd.DataFrame(summary_records)

    # Save results
    _save_results(summary_df, all_decile_rets, decile_avg_returns)

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("DECILE SPREAD RESULTS")
    logger.info("=" * 60)
    print(summary_df.to_string(index=False, float_format="{:.4f}".format))

    return summary_df


def _save_results(
    summary_df: pd.DataFrame,
    all_decile_rets: dict,
    decile_avg_returns: dict,
) -> None:
    """Save experiment 3 results."""

    # Save summary table
    summary_df.to_csv(RESULTS_DIR / "exp3_decile_spread.csv", index=False)
    logger.info("Saved decile spread table")

    # Plot 1: Decile average returns (monotonicity plot)
    if decile_avg_returns:
        n_models = len(decile_avg_returns)
        n_cols = min(4, n_models)
        n_rows = (n_models + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
        fig.suptitle("Exp 3: Decile Average Annualized Returns\n"
                     "(Monotonicity Test, NYSE 1995-2019)",
                     fontsize=12, fontweight="bold")

        if n_models == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = list(axes)
        else:
            axes = [ax for row in axes for ax in row]

        decile_labels = [f"D{d}" for d in range(1, 11)]

        for ax, model_name in zip(axes, ALL_MODEL_NAMES):
            if model_name not in decile_avg_returns:
                ax.set_visible(False)
                continue

            avg_rets = decile_avg_returns[model_name]
            values = [avg_rets.get(f"D{d}", np.nan) for d in range(1, 11)]

            bar_color = "darkorange" if model_name in (
                "RankNet", "LambdaMART", "ListNet", "ListMLE"
            ) else "steelblue"

            ax.bar(range(1, 11), values, color=bar_color, edgecolor="black",
                   linewidth=0.5, alpha=0.8)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_title(model_name, fontsize=10, fontweight="bold")
            ax.set_xlabel("Decile")
            ax.set_ylabel("Ann. Return")
            ax.set_xticks(range(1, 11))
            ax.grid(axis="y", alpha=0.3)

        # Hide unused axes
        for ax in axes[len(decile_avg_returns):]:
            ax.set_visible(False)

        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "exp3_decile_monotonicity.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved decile monotonicity plot")

    # Plot 2: Cumulative spread returns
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
        if model_name not in all_decile_rets:
            continue

        decile_df = all_decile_rets[model_name]
        if "D10-D1" not in decile_df.columns:
            continue

        spread_rets = decile_df["D10-D1"].dropna()
        if len(spread_rets) == 0:
            continue

        cumret = (1 + spread_rets).cumprod()
        color, ls, lw = model_styles.get(model_name, ("gray", "-", 1.0))
        ax.plot(cumret.index, cumret.values,
                label=model_name, color=color, linestyle=ls, linewidth=lw)

    ax.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    ax.set_title("Exp 3: Cumulative Returns of D10-D1 Spread Portfolios\n"
                 "(NYSE 1995-2019, 15% Target Vol)",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp3_spread_cumulative.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved spread cumulative returns plot")

    # Plot 3: Spread Sharpe comparison
    if len(summary_df) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("Exp 3: Decile Spread Performance", fontsize=12, fontweight="bold")

        bar_colors = {
            "Random": "lightgray", "JT": "steelblue", "Baz": "royalblue",
            "MLP": "cornflowerblue", "RankNet": "darkorange",
            "LambdaMART": "red", "ListNet": "green", "ListMLE": "purple"
        }

        for ax, (col, title) in zip(axes, [
            ("Spread_Return", "D10-D1 Annualized Return"),
            ("Spread_Sharpe", "D10-D1 Sharpe Ratio"),
        ]):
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
        plt.savefig(RESULTS_DIR / "exp3_spread_metrics.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved spread metrics plot")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Exp 3: Decile Monotonicity")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--synthetic", action="store_true", default=True)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    results = run_exp3(
        n_tuning_trials=args.trials,
        use_synthetic=args.synthetic,
        scores_cache=not args.no_cache,
    )
    print("\nFinal Results:")
    print(results.to_string(index=False, float_format="{:.4f}".format))
