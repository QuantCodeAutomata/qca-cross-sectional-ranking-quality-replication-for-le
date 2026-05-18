# Repository Knowledge: LTR Momentum Replication

## Project Summary
Replication of learning-to-rank (LTR) models for cross-sectional momentum strategies
in the NYSE universe (1980-2019). Three experiments test ranking quality, trading
performance, and decile monotonicity.

## Key Architecture Decisions

### Data
- Synthetic CRSP-like data generated when real CRSP unavailable
- Cache stored at `data/crsp_daily.parquet`
- Monthly rebalance calendar: last trading day of each month
- Walk-forward scores cached at `results/scores_cache.pkl`

### Feature Engineering (22 features)
- 3 raw cumulative returns (3m, 6m, 12m)
- 3 normalized returns (ret / sigma_daily / sqrt(horizon))
- 1 Baz composite signal (mean of phi(MACD) across 3 span pairs)
- 15 MACD signals (3 span pairs × 5 time lags)
- MACD spans: (8,24), (16,48), (32,96)
- MACD lags: current, 1m, 3m, 6m, 12m

### Models
- Random: random scores
- JT: feature index 2 (ret_12m)
- Baz: feature index 6 (baz_composite)
- MLP: MSE regression, then rank
- RankNet: pairwise logistic loss
- LambdaMART: xgboost rank:ndcg (Context7 confirmed)
- ListNet: top-1 cross-entropy loss
- ListMLE: Plackett-Luce NLL loss

### Walk-Forward Schedule
- Block 1: Train 1980-1994, OOS 1995-1999
- Block 2: Train 1980-1999, OOS 2000-2004
- Block 3: Train 1980-2004, OOS 2005-2009
- Block 4: Train 1980-2009, OOS 2010-2014
- Block 5: Train 1980-2014, OOS 2015-2019
- Expanding window (all prior data used)

### Portfolio Construction
- 100 long / 100 short (fallback: min(100, floor(N/2)) per side)
- Inverse-volatility scaling: r_CSM = (1/n) * sum X_i * (sigma_tgt/sigma_i) * r_i
- sigma_tgt = 0.15 (annualized)
- sigma_i = 63-day EWMA daily vol, annualized by sqrt(252)

## Replication Assumptions (Documented)
1. Normalized returns: cumulative_return / (sigma_daily * sqrt(horizon_days))
2. Baz phi: sigmoid 2/(1+exp(-x)) - 1 (monotone, bounded in (-1,1))
3. Adjusted close prices for return calculations
4. Delisting: removed at last available price date
5. Walk-forward: expanding window (not rolling)
6. Hyperparameter tuning: Optuna (20 trials default, paper uses 50 hyperopt)

## Common Issues
- `scores_cache.pkl` must be deleted if pipeline parameters change
- Neural models require sufficient training data (>10 months)
- LambdaMART requires groups sorted by query index
- Feature matrix may have NaN for stocks with insufficient history

## Test Commands
```bash
pytest tests/ -v                    # Run all tests
pytest tests/test_metrics.py -v     # Metrics tests only
pytest tests/test_models.py -v      # Model tests only
```

## Experiment Commands
```bash
python exp/run_all_experiments.py   # Run all experiments
python exp/exp_1_ranking_quality.py # Exp 1 only
python exp/exp_2_trading_performance.py # Exp 2 only
python exp/exp_3_decile_monotonicity.py # Exp 3 only
```

## Library Choices (Context7 Research)
- xgboost rank:ndcg: Context7 confirmed for LambdaMART
- PyTorch: custom neural LTR (no single library covers paper's grouped monthly design)
- scipy.stats.kendalltau: for Kendall's Tau
- Custom NDCG: paper-specific decile relevance labels
- Optuna: hyperparameter tuning (replaces hyperopt for simplicity)
