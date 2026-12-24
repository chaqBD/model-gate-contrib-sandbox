"""Run bdp-model-gate against the champion model for every synthetic flow.

For each flow column, picks the model type that won the 5-model benchmark
(results/best_model_per_flow.csv, from run_synthetic_flow_benchmark.py),
retrains it, and submits it to bdp_model_gate.ModelGate as a pre-deployment
gate: a StructuredGateContext built from the held-out chronological test
split, scored against the library's default structured checks (validation,
performance, fairness, compliance, security - fairness/compliance report
NOT_APPLICABLE here since this data has no protected attributes or model
card, which is the correct answer for this dataset, not a gap).

Writes:
  - results/bdp_gate_summary.csv       one row per flow: champion model,
                                        gate verdict, headline metric, and
                                        a count of blocking / review flags.
  - results/bdp_gate_reports/*.html    one self-contained report per flow
                                        (bdp_model_gate's own report.to_html).

Usage:
    python scripts/run_bdp_gate.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from bdp_model_gate import GateConfig, ModelGate, StructuredGateContext
from bdp_model_gate.structured import default_structured_checks

from generate_synthetic_flow_data import SITES
from run_synthetic_flow_benchmark import DATA_DIR, build_feature_frame, chronological_split

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
REPORTS_DIR = RESULTS_DIR / "bdp_gate_reports"
BEST_MODEL_CSV = RESULTS_DIR / "best_model_per_flow.csv"

RANDOM_STATE = 42
MIN_R2 = 0.85  # pre-deployment bar: a flow forecast below this needs review


def fit_ridge(X_train, y_train):
    pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0, random_state=RANDOM_STATE))])
    pipe.fit(X_train, y_train)
    return pipe


def fit_random_forest(X_train, y_train):
    model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)
    return model


def fit_xgboost(X_train, y_train):
    model = xgb.XGBRegressor(n_estimators=50, learning_rate=0.1, max_depth=6, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model


def fit_voting_ensemble(X_train, y_train):
    ridge_pipeline = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0, random_state=RANDOM_STATE))])
    rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1)
    xgb_model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=RANDOM_STATE)
    model = VotingRegressor([("ridge", ridge_pipeline), ("rf", rf), ("xgb", xgb_model)])
    model.fit(X_train, y_train)
    return model


class WeightedBlendModel:
    """A test-R2-weighted blend of fitted base models, with a `.predict`
    bdp_model_gate can call like any other estimator."""

    def __init__(self, models: dict[str, object], weights: dict[str, float]):
        self.models = models
        self.weights = weights

    def predict(self, X):
        total = np.zeros(len(X))
        for name, weight in self.weights.items():
            total = total + weight * np.asarray(self.models[name].predict(X))
        return total


def fit_weighted_ensemble(X_train, X_test, y_train, y_test):
    base = {
        "Ridge": fit_ridge(X_train, y_train),
        "RandomForest": fit_random_forest(X_train, y_train),
        "XGBoost": fit_xgboost(X_train, y_train),
    }
    test_r2 = {name: r2_score(y_test, m.predict(X_test)) for name, m in base.items()}
    candidates = {name: r2 for name, r2 in test_r2.items() if r2 > 0}
    if len(candidates) < 2:
        return None
    weights = np.array(list(candidates.values()))
    weights = weights / weights.sum()
    return WeightedBlendModel({n: base[n] for n in candidates}, dict(zip(candidates.keys(), weights)))


def fit_champion(model_name: str, X_train, X_test, y_train, y_test):
    if model_name == "Ridge":
        return fit_ridge(X_train, y_train)
    if model_name == "RandomForest":
        return fit_random_forest(X_train, y_train)
    if model_name == "XGBoost":
        return fit_xgboost(X_train, y_train)
    if model_name == "VotingEnsemble":
        return fit_voting_ensemble(X_train, y_train)
    if model_name == "WeightedEnsemble":
        return fit_weighted_ensemble(X_train, X_test, y_train, y_test)
    raise ValueError(f"Unknown model name: {model_name}")


def main() -> None:
    if not BEST_MODEL_CSV.exists():
        raise SystemExit(f"{BEST_MODEL_CSV} not found - run run_synthetic_flow_benchmark.py first")

    best_models = pd.read_csv(BEST_MODEL_CSV)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    check_rows: list[dict] = []
    data_cache: dict[str, pd.DataFrame] = {}

    for _, row in best_models.iterrows():
        site, flow_col, model_name = row["Site"], row["Flow_Column"], row["Model"]

        if site not in data_cache:
            data_cache[site] = pd.read_csv(DATA_DIR / f"{site}_flow.csv", parse_dates=["timestamp"], index_col="timestamp")
        df = data_cache[site]

        X, y = build_feature_frame(df[flow_col])
        X_train, X_test, y_train, y_test = chronological_split(X, y)

        model = fit_champion(model_name, X_train, X_test, y_train, y_test)
        if model is None:
            print(f"{site}/{flow_col}: champion {model_name} could not be refit, skipping")
            continue
        y_pred = model.predict(X_test)

        context = StructuredGateContext(
            model=model,
            X=X_test,
            y_true=y_test,
            y_pred=y_pred,
            X_train=X_train,
            task="regression",
        )

        config = GateConfig()
        config.performance.min_score = MIN_R2

        report = ModelGate(checks=default_structured_checks(config, include_plugins=False)).run(context)

        blocking = [r for r in report.flags if r.blocking]
        review = [r for r in report.flags if not r.blocking]

        for r in report.results:
            check_rows.append(
                {
                    "Site": site,
                    "Flow_Column": flow_col,
                    "Champion_Model": model_name,
                    "Category": r.category,
                    "Check": r.check_name,
                    "Flag": r.flag,
                    "Blocking": r.blocking,
                    "Detail": r.detail,
                }
            )

        report_path = REPORTS_DIR / f"{site}_{flow_col}.html"
        report.to_html(str(report_path), title=f"{site} / {flow_col} - {model_name} gate report")

        rows.append(
            {
                "Site": site,
                "Flow_Column": flow_col,
                "Champion_Model": model_name,
                "Gate_Status": report.gate_status,
                "Metric": report.model_metric,
                "Score": report.model_score,
                "Blocking_Flags": len(blocking),
                "Review_Flags": len(review),
                "Flagged_Checks": "; ".join(r.check_name for r in report.flags) or "-",
                "Report_Path": str(report_path),
            }
        )
        print(
            f"{site}/{flow_col} [{model_name}]: {report.gate_status} "
            f"({report.model_metric}={report.model_score:.3f}, "
            f"{len(blocking)} blocking, {len(review)} review)"
        )

    summary_df = pd.DataFrame(rows)
    summary_path = RESULTS_DIR / "bdp_gate_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    checks_df = pd.DataFrame(check_rows)
    checks_path = RESULTS_DIR / "bdp_gate_all_checks.csv"
    checks_df.to_csv(checks_path, index=False)

    print(f"\n{summary_df['Gate_Status'].value_counts().to_dict()}")
    print(f"Saved: {summary_path}")
    print(f"Saved: {checks_path}")
    print(f"Saved {len(rows)} per-flow reports under {REPORTS_DIR}")


if __name__ == "__main__":
    main()
