"""Quick benchmark of model training times."""
import sys
import time
import logging

logging.basicConfig(level=logging.WARNING)
sys.path.insert(0, ".")

import numpy as np
from src.models import create_model
from src.pipeline import build_grouped_dataset
from src.data_loader import load_crsp_data, build_monthly_rebalance_calendar
from src.features import build_feature_panel
from src.pipeline import _precompute_eligibility_panel, _precompute_fwd_return_panel
from pathlib import Path

print("Loading data...", flush=True)
daily = load_crsp_data(use_synthetic=True)
rebal = build_monthly_rebalance_calendar(daily)
fp = build_feature_panel(daily, rebal, cache_path=Path("data/feature_panel.pkl"))
ep = _precompute_eligibility_panel(daily, rebal, cache_path=Path("data/eligibility_panel.pkl"))
frp = _precompute_fwd_return_panel(daily, rebal, cache_path=Path("data/fwd_ret_panel.pkl"))

X_list, y_list, dates, permnos = build_grouped_dataset(
    daily, rebal, end_date="1994-12-31",
    feature_panel=fp, fwd_ret_panel=frp, eligibility_panel=ep
)
n_months = len(X_list)
n_examples = sum(len(x) for x in X_list)
print(f"Block1: {n_months} months, {n_examples} examples", flush=True)

split = int(0.9 * n_months)
X_tr, y_tr = X_list[:split], y_list[:split]
X_val, y_val = X_list[split:], y_list[split:]

for model_name in ["RankNet", "LambdaMART", "ListNet", "ListMLE", "MLP"]:
    t0 = time.time()
    model = create_model(model_name)
    model.fit(X_tr, y_tr, X_val, y_val)
    elapsed = time.time() - t0
    print(f"{model_name}: {elapsed:.1f}s", flush=True)

print("Done!", flush=True)
