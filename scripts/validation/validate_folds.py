"""Stage 4: independent leakage and validity checks for results/validation/folds.csv.

Checks deliberately recompute identity from the raw predictor values instead of trusting
`feature_group`, so a bug in grouping would also be caught. Any failure raises AssertionError.

Run from the repository root:  python scripts/validation/validate_folds.py
Writes results/validation/validation_checks.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from create_folds import make_folds  # noqa: E402
from protocol import FOLDS_PATH, N_INNER, N_OUTER, ROOT, load_data, load_folds  # noqa: E402

MAX_SHARE_DEVIATION = 0.02   # each fold's phishing share within 2 percentage points of overall
MAX_SIZE_DEVIATION = 0.10    # each fold's size within 10% of n / K


def vector_keys(X: pd.DataFrame) -> np.ndarray:
    """Exact predictor vector as a hashable string (target excluded)."""
    return X.astype(str).agg(",".join, axis=1).to_numpy()


def check_partition(name, keys, groups, y, part, train_mask, test_mask, k_expected, checks):
    """Generic checks for one partitioning of a subset of rows into folds 1..k_expected."""
    labels = sorted(pd.unique(part[train_mask | test_mask]))
    assert labels == list(range(1, k_expected + 1)), f"{name}: fold labels {labels}"
    overall = y[train_mask | test_mask].mean()
    n_sub = (train_mask | test_mask).sum()
    worst_share, worst_size = 0.0, 0.0
    for j in labels:
        held = (part == j) & (train_mask | test_mask)
        rest = (part != j) & (train_mask | test_mask)
        # 1. no group and no identical predictor vector on both sides
        assert not set(groups[held]) & set(groups[rest]), f"{name} fold {j}: feature_group crosses"
        assert not set(keys[held]) & set(keys[rest]), f"{name} fold {j}: identical vector crosses"
        # 2. both classes present, stratification and size balance
        assert set(y[held]) == {0, 1}, f"{name} fold {j}: missing a class"
        worst_share = max(worst_share, abs(y[held].mean() - overall))
        worst_size = max(worst_size, abs(held.sum() / (n_sub / k_expected) - 1))
    assert worst_share <= MAX_SHARE_DEVIATION, f"{name}: class share deviation {worst_share:.4f}"
    assert worst_size <= MAX_SIZE_DEVIATION, f"{name}: size deviation {worst_size:.4f}"
    checks.append({"partition": name, "groups_disjoint": True, "vectors_disjoint": True,
                   "max_phishing_share_deviation": round(float(worst_share), 5),
                   "max_relative_size_deviation": round(float(worst_size), 5)})


def main():
    df, X, y, groups = load_data()
    folds = load_folds()
    keys = vector_keys(X)
    n = len(df)

    # Alignment with the data file
    assert len(folds) == n
    assert (folds["row_id"].to_numpy() == df["row_id"].to_numpy()).all()
    assert (folds["is_phishing"].to_numpy() == y).all()
    assert (folds["feature_group"].to_numpy() == groups).all()
    # feature_group must mean "identical predictor vector" (one vector per group, one group per vector)
    pairs = pd.DataFrame({"g": groups, "v": keys}).drop_duplicates()
    assert pairs["g"].is_unique and pairs["v"].is_unique

    outer = folds["outer_fold"].to_numpy()
    assert not pd.isna(outer).any(), "every row needs exactly one outer fold"
    everyone = np.ones(n, dtype=bool)
    checks = []
    check_partition("outer", keys, groups, y, outer, everyone, np.zeros(n, bool), N_OUTER, checks)

    for k in range(1, N_OUTER + 1):
        inner = folds[f"inner_fold_o{k}"].to_numpy(dtype=float)
        test = outer == k
        # Held-out rows never receive an inner fold (cannot influence tuning)
        assert np.isnan(inner[test]).all(), f"outer {k}: held-out rows appear in inner folds"
        assert not np.isnan(inner[~test]).any(), f"outer {k}: training rows missing inner fold"
        check_partition(f"inner_o{k}", keys, groups, y, np.nan_to_num(inner).astype(int),
                        ~test, np.zeros(n, bool), N_INNER, checks)

    # Conflicting-label groups stay intact (all their rows in one outer fold)
    conflict = pd.DataFrame({"g": groups, "y": y, "f": outer}).groupby("g").agg(ny=("y", "nunique"), nf=("f", "nunique"))
    assert (conflict.loc[conflict.ny > 1, "nf"] == 1).all()

    # Reproducibility: regenerating with the recorded seed gives the identical assignment
    outer2, inner2 = make_folds(y, groups)
    assert (outer2 == outer).all()
    for name, col in inner2.items():
        assert np.array_equal(np.nan_to_num(col, nan=-1), np.nan_to_num(folds[name].to_numpy(dtype=float), nan=-1))

    result = {
        "status": "PASS", "n_rows": n, "n_groups": int(len(set(groups))),
        "n_conflicting_groups_kept_intact": int((conflict.ny > 1).sum()),
        "reproducible_from_seed": True,
        "tolerances": {"phishing_share": MAX_SHARE_DEVIATION, "relative_size": MAX_SIZE_DEVIATION},
        "partitions": checks,
    }
    out = FOLDS_PATH.parent / "validation_checks.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"PASS: {len(checks)} partitions (1 outer + {N_OUTER} inner) group/vector-disjoint, stratified, "
          f"balanced and reproducible. Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
