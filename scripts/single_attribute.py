"""Evaluate each original attribute on the saved nested group-aware folds."""

import hashlib
import json
import platform
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

from validation.protocol import (
    DATA_PATH,
    FOLDS_PATH,
    N_INNER,
    N_OUTER,
    PRIMARY_METRIC,
    ROOT,
    SEED,
    THRESHOLD,
    compute_metrics,
    inner_splits,
    load_data,
    load_folds,
    make_pipeline,
    outer_splits,
)

RESULTS = ROOT / "results/single_attribute"
FIGURE = ROOT / "report/images/single_attribute/top_attributes.png"
BASELINE = "prevalence_baseline"
C_VALUES = (0.01, 0.1, 1.0, 10.0)
MODEL_PARAMETERS = {"solver": "lbfgs", "l1_ratio": 0.0, "max_iter": 2000}
COUNT_COLUMNS = ["tn", "fp", "fn", "tp", "n"]


def evaluate():
    data, predictors, y, _ = load_data()
    folds = load_folds()
    for column in ("row_id", "feature_group", "is_phishing"):
        if not np.array_equal(data[column].to_numpy(), folds[column].to_numpy()):
            raise ValueError(f"Saved folds do not align with the data on {column}")
    if set(folds["outer_fold"]) != set(range(1, N_OUTER + 1)):
        raise ValueError("Saved outer fold IDs do not match the protocol")

    fold_results = []
    predictions = []
    for fold, train, test in outer_splits(folds):
        inner = inner_splits(folds, fold)
        if len(inner) != N_INNER:
            raise ValueError(f"Outer fold {fold} does not have {N_INNER} inner folds")

        experiments = [(BASELINE, np.full(len(test), y[train].mean()), None, None)]
        for attribute in predictors.columns:
            x = predictors[[attribute]]
            pipeline = make_pipeline(LogisticRegression(**MODEL_PARAMETERS), features=[attribute])
            search = GridSearchCV(
                pipeline, {"model__C": C_VALUES}, cv=inner, scoring=PRIMARY_METRIC,
                error_score="raise",
            )
            search.fit(x.iloc[train], y[train])
            positive = list(search.classes_).index(1)
            p_phishing = search.predict_proba(x.iloc[test])[:, positive]
            experiments.append((attribute, p_phishing, search.best_params_["model__C"],
                                search.best_score_))

        for attribute, probabilities, selected_c, inner_auc in experiments:
            fold_results.append({
                "attribute": attribute,
                "outer_fold": fold,
                "selected_c": selected_c,
                "inner_mean_roc_auc": inner_auc,
                **compute_metrics(y[test], probabilities),
            })
            predictions.append(pd.DataFrame({
                "attribute": attribute,
                "row_id": data["row_id"].to_numpy()[test],
                "outer_fold": fold,
                "y_true": y[test],
                "p_phishing": probabilities,
                "y_pred": (probabilities >= THRESHOLD).astype(int),
            }))

        print(f"Evaluated outer fold {fold}/{N_OUTER}", flush=True)

    return pd.DataFrame(fold_results), pd.concat(predictions, ignore_index=True)


def summarize(fold_results):
    grouped = fold_results.groupby("attribute")
    score_columns = fold_results.columns.difference([
        "attribute", "outer_fold", "selected_c", "inner_mean_roc_auc", *COUNT_COLUMNS,
    ], sort=False)
    means = grouped[score_columns].mean().add_suffix("_mean")
    deviations = grouped[score_columns].std().add_suffix("_sd")
    counts = grouped[COUNT_COLUMNS].sum().add_suffix("_pooled")
    summary = pd.concat([means, deviations, counts], axis=1).reset_index()
    auc_column = f"{PRIMARY_METRIC}_mean"
    baseline = summary["attribute"].eq(BASELINE)
    ranked = summary.loc[~baseline].sort_values([auc_column, "attribute"], ascending=[False, True])
    ranked = pd.concat([ranked, summary.loc[baseline]], ignore_index=True)
    rank = pd.array([*range(1, len(ranked)), None], dtype="Int64")
    ranked.insert(0, "rank", rank)
    return ranked


def plot_top_attributes(summary):
    top = summary.iloc[:8]
    baseline_auc = summary.loc[summary["attribute"].eq(BASELINE), "roc_auc_mean"].item()
    positions = np.arange(len(top))
    figure = Figure(figsize=(10.2, 3.75), layout="constrained")
    ranking, errors = figure.subplots(1, 2, sharey=True, width_ratios=(1, 1.15))
    ranking.errorbar(
        top["roc_auc_mean"], positions, xerr=top["roc_auc_sd"], fmt="o", capsize=3,
        color="#215866",
    )
    ranking.axvline(baseline_auc, linestyle="--", linewidth=1.2, color="#666666")
    ranking.set(
        title="Mean ROC AUC ± fold SD",
        yticks=positions, yticklabels=top["attribute"], xlim=(0.47, 1.0),
        xticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    )
    ranking.invert_yaxis()
    errors.scatter(top["recall_phishing_mean"], positions - 0.14, label="Phishing recall",
                   color="#215866", s=35)
    errors.scatter(top["false_positive_rate_mean"], positions + 0.14, label="False-positive rate",
                   color="#a04d26", marker="D", s=30)
    errors.set(title="Mean rates at threshold 0.5", xlim=(-0.03, 1.03),
               xticks=np.linspace(0, 1, 6))
    errors.xaxis.set_major_formatter(PercentFormatter(1))
    errors.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13),
        fontsize=8.5, ncols=2, handletextpad=0.4,
    )
    for ax in (ranking, errors):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.24)
        ax.set_axisbelow(True)

    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE, dpi=190)


def main():
    fold_results, predictions = evaluate()
    comparison = summarize(fold_results)
    RESULTS.mkdir(parents=True, exist_ok=True)
    fold_results.to_csv(RESULTS / "fold_metrics.csv", index=False, float_format="%.12g")
    comparison.to_csv(RESULTS / "comparison.csv", index=False, float_format="%.12g")
    # Keep full probability precision so the archived predictions can reconstruct all metrics.
    with (RESULTS / "oof_predictions.csv.gz").open("wb") as stream:
        predictions.to_csv(
            stream, index=False, float_format="%.17g",
            compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
        )
    provenance = {
        "command": f"python {Path(__file__).relative_to(ROOT).as_posix()}",
        "inputs": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (DATA_PATH, FOLDS_PATH)
        },
        "fold_seed": SEED,
        "outer_folds": N_OUTER,
        "inner_folds": N_INNER,
        "selection_metric": PRIMARY_METRIC,
        "threshold": THRESHOLD,
        "model": "LogisticRegression",
        "fixed_model_parameters": MODEL_PARAMETERS,
        "c_grid": C_VALUES,
        "tie_break": "First grid entry, the strongest regularization among exact ties.",
        "baseline": BASELINE,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    (RESULTS / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    plot_top_attributes(comparison)
    print(comparison[["rank", "attribute", "roc_auc_mean", "roc_auc_sd",
                      "recall_phishing_mean", "false_positive_rate_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
