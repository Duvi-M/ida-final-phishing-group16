"""Stage 5: tune and compare complete models with the shared nested, grouped protocol (Stage 4).

Every model uses all 30 predictors through the shared one-hot pipeline (`make_pipeline`).
For each outer fold k: GridSearchCV over a fixed grid on the outer TRAINING rows only, with the
saved inner folds for k and ROC AUC as criterion; the refitted best model then scores the held-out
outer fold once. Candidates and grids below were fixed before any model was evaluated.

Outputs (results/models/):
    per_fold_metrics.csv    compute_metrics() for every model x outer fold (+ chosen params)
    oof_predictions.csv     row_id, outer_fold, y_true, p_phishing, y_pred for every model
    inner_cv_results.csv    full inner tuning table (mean/SD inner AUC per candidate, per outer fold)
    summary.csv             mean and SD over outer folds per model
    paired_auc.csv          per-fold AUC difference of each model vs the best model
    pooled_confusion.csv    out-of-fold confusion matrix per model (threshold 0.5)
    run_metadata.json       grids, seeds, versions, runtime, command

Run from the repository root:  python scripts/models/run_models.py
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/validation"))
from protocol import (PRIMARY_METRIC, SEED, THRESHOLD, compute_metrics, inner_splits,  # noqa: E402
                      load_data, load_folds, make_pipeline, outer_splits)
from src.preprocessing import assert_group_disjoint  # noqa: E402

OUT = ROOT / "results/models"
MODEL_SEED = SEED  # random_state of every stochastic estimator

# name -> (estimator, grid). Grids fixed in advance (docs/model_comparison.md).
MODELS = {
    "baseline_prior": (DummyClassifier(strategy="prior"), {}),
    "logistic_regression": (
        LogisticRegression(max_iter=5000),
        {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]},
    ),
    "decision_tree": (
        DecisionTreeClassifier(random_state=MODEL_SEED),
        {"model__max_depth": [4, 6, 8, 12, 16, None], "model__min_samples_leaf": [1, 5, 20]},
    ),
    "random_forest": (
        RandomForestClassifier(n_estimators=300, random_state=MODEL_SEED, n_jobs=-1),
        {"model__max_features": ["sqrt", 0.3, 0.5], "model__min_samples_leaf": [1, 3, 10]},
    ),
    "gradient_boosting": (
        # early_stopping off: its internal random split would not respect groups
        HistGradientBoostingClassifier(early_stopping=False, random_state=MODEL_SEED),
        {"model__learning_rate": [0.03, 0.1, 0.3], "model__max_iter": [100, 300],
         "model__max_leaf_nodes": [15, 31]},
    ),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, X, y, groups = load_data()
    folds = load_folds()
    assert (folds["is_phishing"].to_numpy() == y).all()
    group_series = pd.Series(groups)

    fold_rows, oof_rows, inner_rows, runtimes = [], [], [], {}
    for name, (estimator, grid) in MODELS.items():
        t0 = time.time()
        for k, train, test in outer_splits(folds):
            assert_group_disjoint(group_series, train, test)
            search = GridSearchCV(make_pipeline(estimator), grid or {"model__strategy": ["prior"]},
                                  cv=inner_splits(folds, k), scoring=PRIMARY_METRIC,
                                  n_jobs=1 if name == "random_forest" else -1, refit=True)
            search.fit(X.iloc[train], y[train])
            p = search.predict_proba(X.iloc[test])[:, 1]
            params = {key.removeprefix("model__"): v for key, v in search.best_params_.items()}
            fold_rows.append({"model": name, "outer_fold": k, **compute_metrics(y[test], p),
                              "inner_best_auc": search.best_score_, "best_params": json.dumps(params)})
            oof_rows.append(pd.DataFrame({"model": name, "row_id": df["row_id"].to_numpy()[test],
                                          "outer_fold": k, "y_true": y[test], "p_phishing": p,
                                          "y_pred": (p >= THRESHOLD).astype(int)}))
            cv = pd.DataFrame(search.cv_results_)
            inner_rows.append(pd.DataFrame({
                "model": name, "outer_fold": k,
                "params": [json.dumps({a.removeprefix("model__"): v for a, v in d.items()}) for d in cv["params"]],
                "inner_mean_auc": cv["mean_test_score"], "inner_sd_auc": cv["std_test_score"],
                "rank": cv["rank_test_score"]}))
            print(f"{name:20s} fold {k}: outer AUC={fold_rows[-1]['roc_auc']:.4f}  "
                  f"inner AUC={search.best_score_:.4f}  {params}", flush=True)
        runtimes[name] = round(time.time() - t0, 1)

    per_fold = pd.DataFrame(fold_rows)
    per_fold.to_csv(OUT / "per_fold_metrics.csv", index=False)
    pd.concat(oof_rows).to_csv(OUT / "oof_predictions.csv", index=False)
    pd.concat(inner_rows).to_csv(OUT / "inner_cv_results.csv", index=False)

    metric_cols = ["roc_auc", "average_precision", "recall_phishing", "precision_phishing", "f1_phishing",
                   "false_positive_rate", "balanced_accuracy", "mcc", "accuracy", "brier", "log_loss"]
    summary = per_fold.groupby("model", sort=False)[metric_cols].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.sort_values("roc_auc_mean", ascending=False)
    summary.to_csv(OUT / "summary.csv")

    auc = per_fold.pivot(index="outer_fold", columns="model", values="roc_auc")
    best = summary.index[0]
    paired = pd.DataFrame({"model": m, "mean_diff_vs_best": (auc[m] - auc[best]).mean(),
                           "sd_diff": (auc[m] - auc[best]).std(),
                           "folds_better_than_best": int((auc[m] > auc[best]).sum()),
                           **{f"diff_fold{k}": auc.loc[k, m] - auc.loc[k, best] for k in auc.index}}
                          for m in summary.index)
    paired.insert(1, "best_model", best)
    paired.to_csv(OUT / "paired_auc.csv", index=False)

    pooled = per_fold.groupby("model", sort=False)[["tp", "fp", "tn", "fn"]].sum().loc[summary.index]
    pooled.to_csv(OUT / "pooled_confusion.csv")

    meta = {
        "command": "python scripts/models/run_models.py",
        "protocol": "docs/validation_protocol.md (5x5 nested StratifiedGroupKFold, folds from results/validation/folds.csv)",
        "fold_seed": SEED, "model_seed": MODEL_SEED, "threshold": THRESHOLD, "tuning_metric": PRIMARY_METRIC,
        "grids": {n: {k.removeprefix("model__"): v for k, v in g.items()} for n, (_, g) in MODELS.items()},
        "fixed_params": {n: {k: v for k, v in e.get_params().items() if k != "n_jobs"} for n, (e, _) in MODELS.items()},
        "best_model_by_mean_outer_auc": best,
        "runtime_seconds": runtimes,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
    }
    (OUT / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    print(summary[["roc_auc_mean", "roc_auc_std", "recall_phishing_mean", "false_positive_rate_mean",
                   "accuracy_mean"]].round(4).to_string())


if __name__ == "__main__":
    main()
