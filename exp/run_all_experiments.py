"""
Master script to run all three experiments and generate RESULTS.md.

Usage:
    python exp/run_all_experiments.py [--trials N] [--synthetic] [--no-cache]
"""

import sys
import logging
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def run_all(n_tuning_trials: int = 3, use_synthetic: bool = True, scores_cache: bool = True):
    """Run all three experiments and generate RESULTS.md."""

    logger.info("=" * 70)
    logger.info("RUNNING ALL EXPERIMENTS: LTR Momentum Replication")
    logger.info("=" * 70)

    results = {}

    # Experiment 1: Ranking Quality
    logger.info("\n>>> Running Experiment 1: Cross-Sectional Ranking Quality")
    try:
        from exp.exp_1_ranking_quality import run_exp1
        exp1_results = run_exp1(
            n_tuning_trials=n_tuning_trials,
            use_synthetic=use_synthetic,
            scores_cache=scores_cache,
        )
        results["exp1"] = exp1_results
        logger.info("Experiment 1 completed successfully")
    except Exception as e:
        logger.error(f"Experiment 1 failed: {e}")
        import traceback
        traceback.print_exc()
        results["exp1"] = None

    # Experiment 2: Trading Performance
    logger.info("\n>>> Running Experiment 2: Long-Short Trading Performance")
    try:
        from exp.exp_2_trading_performance import run_exp2
        exp2_results = run_exp2(
            n_tuning_trials=n_tuning_trials,
            use_synthetic=use_synthetic,
            scores_cache=scores_cache,
        )
        results["exp2"] = exp2_results
        logger.info("Experiment 2 completed successfully")
    except Exception as e:
        logger.error(f"Experiment 2 failed: {e}")
        import traceback
        traceback.print_exc()
        results["exp2"] = None

    # Experiment 3: Decile Monotonicity
    logger.info("\n>>> Running Experiment 3: Decile Monotonicity")
    try:
        from exp.exp_3_decile_monotonicity import run_exp3
        exp3_results = run_exp3(
            n_tuning_trials=n_tuning_trials,
            use_synthetic=use_synthetic,
            scores_cache=scores_cache,
        )
        results["exp3"] = exp3_results
        logger.info("Experiment 3 completed successfully")
    except Exception as e:
        logger.error(f"Experiment 3 failed: {e}")
        import traceback
        traceback.print_exc()
        results["exp3"] = None

    # Generate RESULTS.md
    generate_results_md(results)

    return results


def generate_results_md(results: dict):
    """Generate RESULTS.md with experiment summaries."""

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "# Experiment Results: LTR Momentum Replication",
        "",
        f"**Generated:** {timestamp}",
        "",
        "## Overview",
        "",
        "This document summarizes the results of replicating the paper's experiments on",
        "applying learning-to-rank (LTR) models to cross-sectional momentum strategies",
        "in the NYSE universe (1980–2019).",
        "",
        "**Data:** Synthetic CRSP-like data (real CRSP requires WRDS subscription)",
        "",
        "**Walk-forward schedule:**",
        "- Block 1: Train 1980-1994, OOS 1995-1999",
        "- Block 2: Train 1980-1999, OOS 2000-2004",
        "- Block 3: Train 1980-2004, OOS 2005-2009",
        "- Block 4: Train 1980-2009, OOS 2010-2014",
        "- Block 5: Train 1980-2014, OOS 2015-2019",
        "",
        "**Replication assumptions:**",
        "1. Normalized returns: cumulative_return / (sigma_daily * sqrt(horizon_days))",
        "2. Baz phi function: sigmoid phi(x) = 2/(1+exp(-x)) - 1",
        "3. Expanding window training (all prior data used)",
        "4. Adjusted close prices for return calculations",
        "5. Sigma annualized by sqrt(252) before applying sigma_tgt/sigma_i ratio",
        "",
        "---",
        "",
    ]

    # Experiment 1 results
    lines.extend([
        "## Experiment 1: Cross-Sectional Ranking Quality",
        "",
        "**Hypothesis:** LTR models produce superior monthly cross-sectional rankings",
        "vs. heuristic and regress-then-rank benchmarks.",
        "",
        "**Metrics:** Kendall's Tau, NDCG@100 (long side), NDCG@100 (short side)",
        "",
    ])

    if results.get("exp1") is not None:
        df = results["exp1"]
        lines.append("### Results Table")
        lines.append("")
        lines.append("| Model | Kendall Tau | NDCG Long@100 | NDCG Short@100 | Paper Tau | Paper NDCG Long |")
        lines.append("|-------|-------------|---------------|----------------|-----------|-----------------|")

        for _, row in df.iterrows():
            tau = f"{row.get('Kendall_Tau', float('nan')):.4f}"
            ndcg_l = f"{row.get('NDCG_Long@100', float('nan')):.4f}"
            ndcg_s = f"{row.get('NDCG_Short@100', float('nan')):.4f}"
            p_tau = f"{row.get('Paper_Tau', float('nan')):.4f}" if 'Paper_Tau' in row else "N/A"
            p_ndcg = f"{row.get('Paper_NDCG_Long', float('nan')):.4f}" if 'Paper_NDCG_Long' in row else "N/A"
            lines.append(f"| {row['Model']} | {tau} | {ndcg_l} | {ndcg_s} | {p_tau} | {p_ndcg} |")

        lines.extend([
            "",
            "### Qualitative Assessment",
            "",
        ])

        # Check if LTR models outperform benchmarks
        ltr_models = ["RankNet", "LambdaMART", "ListNet", "ListMLE"]
        benchmark_models = ["Random", "JT", "Baz", "MLP"]

        df_indexed = df.set_index("Model")
        ltr_tau = df_indexed.loc[
            [m for m in ltr_models if m in df_indexed.index], "Kendall_Tau"
        ].mean() if any(m in df_indexed.index for m in ltr_models) else float("nan")
        bench_tau = df_indexed.loc[
            [m for m in benchmark_models if m in df_indexed.index], "Kendall_Tau"
        ].mean() if any(m in df_indexed.index for m in benchmark_models) else float("nan")

        if not np.isnan(ltr_tau) and not np.isnan(bench_tau):
            if ltr_tau > bench_tau:
                lines.append(
                    f"✅ **LTR models outperform benchmarks on Kendall's Tau** "
                    f"(LTR avg: {ltr_tau:.4f} vs Benchmark avg: {bench_tau:.4f})"
                )
            else:
                lines.append(
                    f"⚠️ LTR models do not clearly outperform benchmarks on Kendall's Tau "
                    f"(LTR avg: {ltr_tau:.4f} vs Benchmark avg: {bench_tau:.4f})"
                )
    else:
        lines.append("*Experiment 1 did not complete successfully.*")

    lines.extend(["", "---", ""])

    # Experiment 2 results
    lines.extend([
        "## Experiment 2: Long-Short Trading Performance",
        "",
        "**Hypothesis:** LTR strategies outperform benchmarks in out-of-sample trading.",
        "",
        "**Portfolio:** 100-long / 100-short, inverse-volatility scaled to 15% target vol.",
        "",
    ])

    if results.get("exp2") is not None:
        df = results["exp2"]
        lines.append("### Results Table")
        lines.append("")
        lines.append("| Model | Ann Return | Ann Vol | Sharpe | Sortino | Max DD | Paper Sharpe |")
        lines.append("|-------|-----------|---------|--------|---------|--------|--------------|")

        for _, row in df.iterrows():
            ret = f"{row.get('Ann_Return', float('nan')):.3f}"
            vol = f"{row.get('Ann_Vol', float('nan')):.3f}"
            sharpe = f"{row.get('Sharpe', float('nan')):.3f}"
            sortino = f"{row.get('Sortino', float('nan')):.3f}"
            mdd = f"{row.get('Max_DD', float('nan')):.3f}"
            p_sharpe = f"{row.get('Paper_Sharpe', float('nan')):.3f}" if 'Paper_Sharpe' in row else "N/A"
            lines.append(f"| {row['Model']} | {ret} | {vol} | {sharpe} | {sortino} | {mdd} | {p_sharpe} |")

        lines.extend(["", "### Qualitative Assessment", ""])

        df_indexed = df.set_index("Model")
        ltr_models = ["RankNet", "LambdaMART", "ListNet", "ListMLE"]
        benchmark_models = ["Random", "JT", "Baz", "MLP"]

        ltr_sharpe = df_indexed.loc[
            [m for m in ltr_models if m in df_indexed.index], "Sharpe"
        ].mean() if any(m in df_indexed.index for m in ltr_models) else float("nan")
        bench_sharpe = df_indexed.loc[
            [m for m in benchmark_models if m in df_indexed.index], "Sharpe"
        ].mean() if any(m in df_indexed.index for m in benchmark_models) else float("nan")

        if not np.isnan(ltr_sharpe) and not np.isnan(bench_sharpe):
            if ltr_sharpe > bench_sharpe:
                lines.append(
                    f"✅ **LTR strategies outperform benchmarks on Sharpe ratio** "
                    f"(LTR avg: {ltr_sharpe:.3f} vs Benchmark avg: {bench_sharpe:.3f})"
                )
            else:
                lines.append(
                    f"⚠️ LTR strategies do not clearly outperform benchmarks on Sharpe "
                    f"(LTR avg: {ltr_sharpe:.3f} vs Benchmark avg: {bench_sharpe:.3f})"
                )
    else:
        lines.append("*Experiment 2 did not complete successfully.*")

    lines.extend(["", "---", ""])

    # Experiment 3 results
    lines.extend([
        "## Experiment 3: Decile Monotonicity and Return-Spread",
        "",
        "**Hypothesis:** Better rankings translate into stronger decile monotonicity",
        "and larger top-minus-bottom decile return spreads.",
        "",
    ])

    if results.get("exp3") is not None:
        df = results["exp3"]
        lines.append("### Decile Spread Results Table")
        lines.append("")
        lines.append("| Model | Spread Return | Spread Vol | Spread Sharpe | Paper Spread Return | Paper Spread Sharpe |")
        lines.append("|-------|--------------|------------|---------------|---------------------|---------------------|")

        for _, row in df.iterrows():
            ret = f"{row.get('Spread_Return', float('nan')):.3f}"
            vol = f"{row.get('Spread_Vol', float('nan')):.3f}"
            sharpe = f"{row.get('Spread_Sharpe', float('nan')):.3f}"
            p_ret = f"{row.get('Paper_Spread_Return', float('nan')):.3f}" if 'Paper_Spread_Return' in row else "N/A"
            p_sharpe = f"{row.get('Paper_Spread_Sharpe', float('nan')):.3f}" if 'Paper_Spread_Sharpe' in row else "N/A"
            lines.append(f"| {row['Model']} | {ret} | {vol} | {sharpe} | {p_ret} | {p_sharpe} |")

        lines.extend(["", "### Qualitative Assessment", ""])

        df_indexed = df.set_index("Model")
        ltr_models = ["RankNet", "LambdaMART", "ListNet", "ListMLE"]
        benchmark_models = ["Random", "JT", "Baz", "MLP"]

        ltr_spread = df_indexed.loc[
            [m for m in ltr_models if m in df_indexed.index], "Spread_Sharpe"
        ].mean() if any(m in df_indexed.index for m in ltr_models) else float("nan")
        bench_spread = df_indexed.loc[
            [m for m in benchmark_models if m in df_indexed.index], "Spread_Sharpe"
        ].mean() if any(m in df_indexed.index for m in benchmark_models) else float("nan")

        if not np.isnan(ltr_spread) and not np.isnan(bench_spread):
            if ltr_spread > bench_spread:
                lines.append(
                    f"✅ **LTR models produce stronger decile spreads** "
                    f"(LTR avg Sharpe: {ltr_spread:.3f} vs Benchmark avg: {bench_spread:.3f})"
                )
            else:
                lines.append(
                    f"⚠️ LTR models do not clearly produce stronger decile spreads "
                    f"(LTR avg Sharpe: {ltr_spread:.3f} vs Benchmark avg: {bench_spread:.3f})"
                )
    else:
        lines.append("*Experiment 3 did not complete successfully.*")

    lines.extend([
        "",
        "---",
        "",
        "## Generated Artifacts",
        "",
        "| File | Description |",
        "|------|-------------|",
        "| `exp1_ranking_quality.csv` | Ranking metrics per model |",
        "| `exp1_ranking_quality.png` | Bar chart of ranking metrics |",
        "| `exp1_kendall_tau_timeseries.png` | Rolling Kendall's Tau time series |",
        "| `exp2_trading_performance.csv` | Trading performance metrics per model |",
        "| `exp2_cumulative_returns.png` | Cumulative return curves |",
        "| `exp2_performance_metrics.png` | Performance metrics bar chart |",
        "| `exp3_decile_spread.csv` | Decile spread metrics per model |",
        "| `exp3_decile_monotonicity.png` | Decile average returns (monotonicity) |",
        "| `exp3_spread_cumulative.png` | Cumulative spread return curves |",
        "| `exp3_spread_metrics.png` | Spread performance metrics |",
        "",
        "## Notes on Replication",
        "",
        "1. **Data source:** Synthetic CRSP-like data used (real CRSP requires WRDS).",
        "   Results with real data may differ significantly.",
        "",
        "2. **Hyperparameter tuning:** 20 Optuna trials per model per 5-year block.",
        "   Paper uses 50 hyperopt trials; more trials may improve results.",
        "",
        "3. **Neural model training:** Reduced epochs (100 max) with early stopping.",
        "   GPU acceleration not used; CPU training may be slower.",
        "",
        "4. **Ambiguities resolved:**",
        "   - Normalized returns: ret / (sigma_daily * sqrt(horizon))",
        "   - Baz phi: sigmoid 2/(1+exp(-x)) - 1",
        "   - Walk-forward: expanding window",
        "   - Delisting: removed at last available price",
        "",
    ])

    results_md_path = RESULTS_DIR / "RESULTS.md"
    with open(results_md_path, "w") as f:
        f.write("\n".join(lines))

    logger.info(f"Generated RESULTS.md at {results_md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all LTR momentum experiments")
    parser.add_argument("--trials", type=int, default=3,
                        help="Number of hyperparameter tuning trials")
    parser.add_argument("--synthetic", action="store_true", default=True,
                        help="Use synthetic data")
    parser.add_argument("--no-cache", action="store_true",
                        help="Disable score caching")
    args = parser.parse_args()

    run_all(
        n_tuning_trials=args.trials,
        use_synthetic=args.synthetic,
        scores_cache=not args.no_cache,
    )
