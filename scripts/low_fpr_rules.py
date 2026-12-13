"""Explore category-based flagging rules at low false-positive targets."""

import json
from itertools import combinations

import numpy as np
import pandas as pd

from validation.protocol import ROOT, load_data, load_folds, outer_splits

RESULTS = ROOT / "results/low_fpr_rules"
FEATURE_SETS = {
    "ssl_only": ["SSLfinal_State"],
    "anchor_only": ["URL_of_Anchor"],
    "ssl_and_anchor": ["SSLfinal_State", "URL_of_Anchor"],
}
TARGETS = (0.005, 0.01, 0.02)


def select_patterns(counts, target):
    """Maximize training detections under a cap, breaking ties by fewer false alarms."""
    true_positives = counts["sum"].to_numpy()
    false_positives = counts["size"].to_numpy() - true_positives
    max_false_positives = target * false_positives.sum()
    best_score = (0, 0)
    best_indices = []
    for size in range(1, len(counts) + 1):
        for subset in combinations(range(len(counts)), size):
            indices = list(subset)
            false_alarms = false_positives[indices].sum()
            score = (true_positives[indices].sum(), -false_alarms)
            if false_alarms <= max_false_positives and score > best_score:
                best_score = score
                best_indices = indices

    return [tuple(map(int, key)) for key in counts.index[best_indices]], -best_score[1]


def main():
    data, _, y, _ = load_data()
    folds = load_folds()
    for column in ("row_id", "feature_group", "is_phishing"):
        if not np.array_equal(data[column].to_numpy(), folds[column].to_numpy()):
            raise ValueError(f"Saved folds do not align with the data on {column}")
    if folds.groupby("feature_group")["outer_fold"].nunique().gt(1).any():
        raise ValueError("Identical predictor groups cross outer folds")

    rows = []
    for fold, train, test in outer_splits(folds):
        training = data.iloc[train]
        for rule, features in FEATURE_SETS.items():
            counts = training.groupby(features)["is_phishing"].agg(["sum", "size"])
            if len(features) == 1:
                counts.index = pd.MultiIndex.from_arrays([counts.index])
            test_patterns = pd.MultiIndex.from_frame(data.iloc[test][features])
            for target in TARGETS:
                patterns, train_false_alarms = select_patterns(counts, target)
                flagged = test_patterns.isin(patterns)
                rows.append({
                    "outer_fold": fold,
                    "rule": rule,
                    "train_fpr_target": target,
                    "train_fpr": train_false_alarms / np.count_nonzero(y[train] == 0),
                    "flagged_patterns": json.dumps(patterns),
                    "tp": np.count_nonzero(flagged & (y[test] == 1)),
                    "fp": np.count_nonzero(flagged & (y[test] == 0)),
                    "phishing": np.count_nonzero(y[test] == 1),
                    "legitimate": np.count_nonzero(y[test] == 0),
                })

    per_fold = pd.DataFrame(rows)
    per_fold["recall"] = per_fold["tp"] / per_fold["phishing"]
    per_fold["fpr"] = per_fold["fp"] / per_fold["legitimate"]
    pooled = per_fold.groupby(
        ["train_fpr_target", "rule"], as_index=False,
    )[["tp", "fp", "phishing", "legitimate"]].sum()
    pooled["recall"] = pooled["tp"] / pooled["phishing"]
    pooled["fpr"] = pooled["fp"] / pooled["legitimate"]

    RESULTS.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(RESULTS / "per_fold.csv", index=False, float_format="%.10f")
    pooled.to_csv(RESULTS / "summary.csv", index=False, float_format="%.10f")
    print(pooled.to_string(index=False))


if __name__ == "__main__":
    main()
