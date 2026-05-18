# Experiment Results: LTR Momentum Replication

**Generated:** 2026-05-18 22:47:10

## Overview

This document summarizes the results of replicating the paper's experiments on
applying learning-to-rank (LTR) models to cross-sectional momentum strategies
in the NYSE universe (1980–2019).

**Data:** Synthetic CRSP-like data (real CRSP requires WRDS subscription)

**Walk-forward schedule:**
- Block 1: Train 1980-1994, OOS 1995-1999
- Block 2: Train 1980-1999, OOS 2000-2004
- Block 3: Train 1980-2004, OOS 2005-2009
- Block 4: Train 1980-2009, OOS 2010-2014
- Block 5: Train 1980-2014, OOS 2015-2019

**Replication assumptions:**
1. Normalized returns: cumulative_return / (sigma_daily * sqrt(horizon_days))
2. Baz phi function: sigmoid phi(x) = 2/(1+exp(-x)) - 1
3. Expanding window training (all prior data used)
4. Adjusted close prices for return calculations
5. Sigma annualized by sqrt(252) before applying sigma_tgt/sigma_i ratio

---

## Experiment 1: Cross-Sectional Ranking Quality

**Hypothesis:** LTR models produce superior monthly cross-sectional rankings
vs. heuristic and regress-then-rank benchmarks.

**Metrics:** Kendall's Tau, NDCG@100 (long side), NDCG@100 (short side)

### Results Table

| Model | Kendall Tau | NDCG Long@100 | NDCG Short@100 | Paper Tau | Paper NDCG Long |
|-------|-------------|---------------|----------------|-----------|-----------------|
| Random | 0.0058 | 0.4058 | 0.4061 | 0.0000 | 0.5490 |
| JT | 0.0023 | 0.4182 | 0.4188 | 0.0160 | 0.5560 |
| Baz | 0.0035 | 0.3985 | 0.4059 | 0.0130 | 0.5540 |
| MLP | 0.0041 | 0.3992 | 0.4139 | 0.0080 | 0.5490 |
| RankNet | -0.0056 | 0.4023 | 0.4001 | 0.0320 | 0.5650 |
| LambdaMART | -0.0007 | 0.4816 | 0.3083 | 0.0320 | 0.5780 |
| ListNet | -0.0056 | 0.4519 | 0.3417 | 0.0330 | 0.5760 |
| ListMLE | 0.0009 | 0.3598 | 0.4451 | 0.0200 | 0.5650 |

### Qualitative Assessment

⚠️ LTR models do not clearly outperform benchmarks on Kendall's Tau (LTR avg: -0.0027 vs Benchmark avg: 0.0039)

---

## Experiment 2: Long-Short Trading Performance

**Hypothesis:** LTR strategies outperform benchmarks in out-of-sample trading.

**Portfolio:** 100-long / 100-short, inverse-volatility scaled to 15% target vol.

### Results Table

| Model | Ann Return | Ann Vol | Sharpe | Sortino | Max DD | Paper Sharpe |
|-------|-----------|---------|--------|---------|--------|--------------|
| Random | 0.002 | 0.012 | 0.146 | 0.144 | -0.043 | 0.155 |
| JT | 0.004 | 0.010 | 0.360 | 0.374 | -0.023 | 0.551 |
| Baz | 0.004 | 0.011 | 0.351 | 0.357 | -0.024 | 0.696 |
| MLP | 0.004 | 0.011 | 0.356 | 0.386 | -0.035 | 0.265 |
| RankNet | -0.001 | 0.011 | -0.118 | -0.118 | -0.083 | 1.502 |
| LambdaMART | -0.002 | 0.011 | -0.141 | -0.138 | -0.058 | 2.156 |
| ListNet | -0.002 | 0.011 | -0.175 | -0.179 | -0.078 | 1.970 |
| ListMLE | 0.002 | 0.010 | 0.179 | 0.181 | -0.035 | 1.611 |

### Qualitative Assessment

⚠️ LTR strategies do not clearly outperform benchmarks on Sharpe (LTR avg: -0.064 vs Benchmark avg: 0.303)

---

## Experiment 3: Decile Monotonicity and Return-Spread

**Hypothesis:** Better rankings translate into stronger decile monotonicity
and larger top-minus-bottom decile return spreads.

### Decile Spread Results Table

| Model | Spread Return | Spread Vol | Spread Sharpe | Paper Spread Return | Paper Spread Sharpe |
|-------|--------------|------------|---------------|---------------------|---------------------|
| Random | -0.001 | 0.048 | -0.023 | 0.028 | 0.177 |
| JT | -0.012 | 0.046 | -0.263 | 0.094 | 0.565 |
| Baz | 0.005 | 0.049 | 0.093 | 0.107 | 0.664 |
| MLP | 0.002 | 0.049 | 0.051 | 0.097 | 0.578 |
| RankNet | -0.029 | 0.053 | -0.554 | 0.246 | 1.527 |
| LambdaMART | 0.012 | 0.050 | 0.233 | 0.349 | 2.107 |
| ListNet | -0.014 | 0.049 | -0.288 | 0.296 | 1.911 |
| ListMLE | 0.020 | 0.049 | 0.409 | 0.244 | 1.530 |

### Qualitative Assessment

⚠️ LTR models do not clearly produce stronger decile spreads (LTR avg Sharpe: -0.050 vs Benchmark avg: -0.036)

---

## Generated Artifacts

| File | Description |
|------|-------------|
| `exp1_ranking_quality.csv` | Ranking metrics per model |
| `exp1_ranking_quality.png` | Bar chart of ranking metrics |
| `exp1_kendall_tau_timeseries.png` | Rolling Kendall's Tau time series |
| `exp2_trading_performance.csv` | Trading performance metrics per model |
| `exp2_cumulative_returns.png` | Cumulative return curves |
| `exp2_performance_metrics.png` | Performance metrics bar chart |
| `exp3_decile_spread.csv` | Decile spread metrics per model |
| `exp3_decile_monotonicity.png` | Decile average returns (monotonicity) |
| `exp3_spread_cumulative.png` | Cumulative spread return curves |
| `exp3_spread_metrics.png` | Spread performance metrics |

## Notes on Replication

1. **Data source:** Synthetic CRSP-like data used (real CRSP requires WRDS).
   Results with real data may differ significantly.

2. **Hyperparameter tuning:** 20 Optuna trials per model per 5-year block.
   Paper uses 50 hyperopt trials; more trials may improve results.

3. **Neural model training:** Reduced epochs (100 max) with early stopping.
   GPU acceleration not used; CPU training may be slower.

4. **Ambiguities resolved:**
   - Normalized returns: ret / (sigma_daily * sqrt(horizon))
   - Baz phi: sigmoid 2/(1+exp(-x)) - 1
   - Walk-forward: expanding window
   - Delisting: removed at last available price
