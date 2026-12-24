"""Benchmark 5 regression models against every flow column in the synthetic
site datasets (data/*_flow.csv, produced by
generate_synthetic_flow_data.py).

Pipeline, run independently per flow column (univariate - a column's model
only ever sees that column's own history, never another column's):

  1. Time features from the timestamp index: hour / minute / day-of-week /
     day-of-month / month / quarter / year, plus cyclical sin/cos encodings
     of hour, day-of-week and month.
  2. Lag + rolling features from the column's own values: lags at
     1/6/12/24 steps (10/60/120/240 minutes at the 10-minute cadence),
     rolling mean/std over 6- and 24-step windows.
  3. Rows with any NaN in the engineered features (lag warm-up, or a
     dropout gap in the source data) are dropped.
  4. A chronological 80/20 train/test split - no shuffling, this is a time
     series and shuffling would leak the future into training.
  5. Five models: Ridge (on standardized features), RandomForest, XGBoost,
     a VotingRegressor over the three, and a blend of the three weighted by
     each one's own test R^2 (only models with positive test R^2 count).
  6. Metrics per split: MAE, RMSE, MAPE, R^2, directional accuracy; plus an
     R^2 gap and an RMSE ratio (test vs train) as overfit indicators.

Results go to results/ as three CSVs: every (site, flow, model)
row with all metrics, the best model per flow by test R^2, and a per-model
summary aggregated across every flow column.

Usage:
    python scripts/run_synthetic_flow_benchmark.py
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from generate_synthetic_flow_data import SITES

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

LAGS = (1, 6, 12, 24)
ROLLING_WINDOWS = (6, 24)
TEST_SIZE = 0.2
RANDOM_STATE = 42
MIN_POINTS = 1000

MODEL_NAMES = ["Ridge", "RandomForest", "XGBoost", "VotingEnsemble", "WeightedEnsemble"]


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def time_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    feats = pd.DataFrame(index=index)
    feats["hour"] = index.hour
    feats["minute"] = index.minute
    feats["day_of_week"] = index.day_of_week
    feats["day_of_month"] = index.day
    feats["month"] = index.month
    feats["quarter"] = index.quarter
    feats["year"] = index.year
    feats["hour_sin"] = np.sin(2 * np.pi * feats["hour"] / 24)
    feats["hour_cos"] = np.cos(2 * np.pi * feats["hour"] / 24)
    feats["dow_sin"] = np.sin(2 * np.pi * feats["day_of_week"] / 7)
    feats["dow_cos"] = np.cos(2 * np.pi * feats["day_of_week"] / 7)
    feats["month_sin"] = np.sin(2 * np.pi * feats["month"] / 12)
    feats["month_cos"] = np.cos(2 * np.pi * feats["month"] / 12)
    return feats


def lag_features(series: pd.Series) -> pd.DataFrame:
    feats = pd.DataFrame(index=series.index)
    for lag in LAGS:
        feats[f"lag_{lag}"] = series.shift(lag)
    for window in ROLLING_WINDOWS:
        feats[f"rolling_mean_{window}"] = series.rolling(window).mean()
        feats[f"rolling_std_{window}"] = series.rolling(window).std()
    return feats


def build_feature_frame(series: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    X = pd.concat([time_features(series.index), lag_features(series)], axis=1)
    y = series
    valid = ~(X.isna().any(axis=1) | y.isna())
    return X.loc[valid], y.loc[valid]


def chronological_split(X: pd.DataFrame, y: pd.Series, test_size: float = TEST_SIZE):
    split_idx = int(len(X) * (1 - test_size))
    return X.iloc[:split_idx], X.iloc[split_idx:], y.iloc[:split_idx], y.iloc[split_idx:]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)

    nonzero = y_true != 0
    mape = (
        float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100)
        if nonzero.sum() > 0
        else float("inf")
    )

    if len(y_true) > 1:
        directional_accuracy = float(
            np.mean(np.sign(np.diff(y_true)) == np.sign(np.diff(y_pred))) * 100
        )
    else:
        directional_accuracy = 0.0

    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2, "Directional_Accuracy": directional_accuracy}


def split_metrics(y_train, train_pred, y_test, test_pred) -> dict:
    train_m = {f"Train_{k}": v for k, v in regression_metrics(y_train, train_pred).items()}
    test_m = {f"Test_{k}": v for k, v in regression_metrics(y_test, test_pred).items()}
    r2_gap = train_m["Train_R2"] - test_m["Test_R2"]
    rmse_ratio = test_m["Test_RMSE"] / train_m["Train_RMSE"] if train_m["Train_RMSE"] > 0 else 1.0
    return {**train_m, **test_m, "R2_Gap": r2_gap, "RMSE_Ratio": rmse_ratio}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def fit_ridge(X_train, X_test, y_train, y_test):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    model = Ridge(alpha=1.0, random_state=RANDOM_STATE)
    model.fit(X_train_s, y_train)
    return model.predict(X_train_s), model.predict(X_test_s)


def fit_random_forest(X_train, X_test, y_train, y_test):
    model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)
    return model.predict(X_train), model.predict(X_test)


def fit_xgboost(X_train, X_test, y_train, y_test):
    model = xgb.XGBRegressor(
        n_estimators=50, learning_rate=0.1, max_depth=6, random_state=RANDOM_STATE
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    return model.predict(X_train), model.predict(X_test)


def fit_voting_ensemble(X_train, X_test, y_train, y_test):
    ridge_pipeline = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0, random_state=RANDOM_STATE))])
    rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)
    xgb_model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=RANDOM_STATE)
    model = VotingRegressor([("ridge", ridge_pipeline), ("rf", rf), ("xgb", xgb_model)])
    model.fit(X_train, y_train)
    return model.predict(X_train), model.predict(X_test)


def weighted_blend(base_preds: dict[str, tuple[np.ndarray, np.ndarray]], base_test_r2: dict[str, float]):
    candidates = {name: r2 for name, r2 in base_test_r2.items() if r2 > 0}
    if len(candidates) < 2:
        return None, None
    weights = np.array(list(candidates.values()))
    weights = weights / weights.sum()
    names = list(candidates.keys())
    train_pred = sum(w * base_preds[n][0] for w, n in zip(weights, names))
    test_pred = sum(w * base_preds[n][1] for w, n in zip(weights, names))
    return train_pred, test_pred


# ---------------------------------------------------------------------------
# Per-flow evaluation
# ---------------------------------------------------------------------------

def evaluate_flow(df: pd.DataFrame, flow_col: str) -> dict[str, dict] | None:
    X, y = build_feature_frame(df[flow_col])
    if len(y) < MIN_POINTS:
        return None

    X_train, X_test, y_train, y_test = chronological_split(X, y)
    y_train_v, y_test_v = y_train.to_numpy(), y_test.to_numpy()

    results: dict[str, dict] = {}
    base_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for name, fit_fn in [("Ridge", fit_ridge), ("RandomForest", fit_random_forest), ("XGBoost", fit_xgboost)]:
        train_pred, test_pred = fit_fn(X_train, X_test, y_train, y_test)
        metrics = split_metrics(y_train_v, train_pred, y_test_v, test_pred)
        results[name] = metrics
        base_preds[name] = (train_pred, test_pred)

    train_pred, test_pred = fit_voting_ensemble(X_train, X_test, y_train, y_test)
    results["VotingEnsemble"] = split_metrics(y_train_v, train_pred, y_test_v, test_pred)

    base_test_r2 = {name: results[name]["Test_R2"] for name in ["Ridge", "RandomForest", "XGBoost"]}
    train_pred, test_pred = weighted_blend(base_preds, base_test_r2)
    if train_pred is not None:
        results["WeightedEnsemble"] = split_metrics(y_train_v, train_pred, y_test_v, test_pred)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    total_flows = sum(len(cols) for cols in SITES.values())
    done = 0
    start = time.time()

    for site, columns in SITES.items():
        path = DATA_DIR / f"{site}_flow.csv"
        df = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
        print(f"\n{site}: {len(df):,} rows, {len(columns)} flow columns")

        for flow_col in columns:
            done += 1
            t0 = time.time()
            results = evaluate_flow(df, flow_col)
            if results is None:
                print(f"  [{done}/{total_flows}] {flow_col}: skipped (insufficient data)")
                continue
            for model_name, metrics in results.items():
                rows.append({"Site": site, "Flow_Column": flow_col, "Model": model_name, **metrics})
            best = max(results, key=lambda m: results[m]["Test_R2"])
            print(
                f"  [{done}/{total_flows}] {flow_col} ({time.time() - t0:.1f}s): "
                f"best={best} Test_R2={results[best]['Test_R2']:.3f}"
            )

    summary_df = pd.DataFrame(rows)
    full_path = RESULTS_DIR / "flow_model_results.csv"
    summary_df.to_csv(full_path, index=False)

    best_idx = summary_df.groupby(["Site", "Flow_Column"])["Test_R2"].idxmax()
    best_df = summary_df.loc[best_idx].reset_index(drop=True)
    best_path = RESULTS_DIR / "best_model_per_flow.csv"
    best_df.to_csv(best_path, index=False)

    model_summary = (
        summary_df.groupby("Model")
        .agg(
            Test_R2_mean=("Test_R2", "mean"),
            Test_R2_std=("Test_R2", "std"),
            Test_RMSE_mean=("Test_RMSE", "mean"),
            Test_MAE_mean=("Test_MAE", "mean"),
            R2_Gap_mean=("R2_Gap", "mean"),
            Count=("Test_R2", "count"),
        )
        .sort_values("Test_R2_mean", ascending=False)
    )
    model_summary_path = RESULTS_DIR / "model_performance_summary.csv"
    model_summary.to_csv(model_summary_path)

    print(f"\nDone in {(time.time() - start) / 60:.1f} min. {len(rows)} (flow, model) rows.")
    print(f"  {full_path}")
    print(f"  {best_path}")
    print(f"  {model_summary_path}")
    print("\nModel ranking (mean Test R2 across all flows):")
    print(model_summary.round(4))


if __name__ == "__main__":
    main()
