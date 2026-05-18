# Cross-Sectional Ranking Quality Replication for Learning-to-Rank Models in NYSE Momentum

## Overview

This repository replicates the paper's experiments on applying learning-to-rank (LTR) models to cross-sectional momentum strategies in the NYSE universe (1980–2019). The study tests whether pairwise and listwise LTR models produce superior monthly cross-sectional stock rankings compared to heuristic and regress-then-rank benchmarks.

## Experiments

### Exp 1: Cross-Sectional Ranking Quality
Tests whether LTR models (RankNet, LambdaMART, ListNet, ListMLE) produce superior monthly cross-sectional rankings vs. benchmarks (Random, JT, Baz, MLP) using Kendall's Tau and NDCG@100.

### Exp 2: Out-of-Sample Long-Short Trading Performance
Evaluates end-to-end trading results using 100-long/100-short portfolios with inverse-volatility scaling to 15% target volatility.

### Exp 3: Decile Monotonicity and Return-Spread Mechanism
Tests whether better rankings translate into stronger monotonicity across score-sorted decile portfolios and larger top-minus-bottom decile return spreads.

## Repository Structure

```
├── data/               # Data loading and storage
├── src/                # Core implementation
│   ├── data_loader.py  # CRSP data loading via Massive API
│   ├── features.py     # 22-feature predictor construction
│   ├── models.py       # All 8 ranking models
│   ├── metrics.py      # Kendall's Tau, NDCG@100
│   └── portfolio.py    # Portfolio construction and backtesting
├── exp/                # Experiment scripts
│   ├── exp_1_ranking_quality.py
│   ├── exp_2_trading_performance.py
│   └── exp_3_decile_monotonicity.py
├── tests/              # pytest tests
├── results/            # Artifacts (tables, plots, logs)
│   └── RESULTS.md
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
export MASSIVE_TOKEN=your_api_key_here
```

## Running Experiments

```bash
# Run all experiments
python exp/exp_1_ranking_quality.py
python exp/exp_2_trading_performance.py
python exp/exp_3_decile_monotonicity.py

# Run tests
pytest tests/ -v
```

## Key Implementation Assumptions

1. **Normalized returns**: Cumulative return over lookback divided by current ex-ante daily volatility, scaled to horizon.
2. **Baz phi function**: Monotone sigmoid transformation applied to MACD signal.
3. **Walk-forward schedule**: Initial training block ending ~1994, then 5-year OOS blocks through 2019.
4. **Adjusted prices**: Using adjusted close prices for return calculations.
5. **Delisting treatment**: Stocks removed from universe at last available price date.
6. **Sigma annualization**: Daily EWMA volatility annualized by sqrt(252) before applying sigma_tgt/sigma_i ratio.

## Data Source

Data is sourced from CRSP daily stock data via the Massive API. Set `MASSIVE_TOKEN` environment variable with your API key.

## Results

See `results/RESULTS.md` for experiment outcomes and comparison with paper's reported values.
