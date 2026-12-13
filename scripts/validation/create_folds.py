"""Stage 4: create the shared, group-aware, stratified fold assignments.

Output: results/validation/folds.csv with one row per record, keyed by row_id:
    row_id, feature_group, is_phishing, outer_fold, inner_fold_o1 .. inner_fold_o5
`outer_fold` in 1..5 is the record's evaluation fold. `inner_fold_oK` in 1..5 is the record's
tuning fold when outer fold K is held out; it is empty for records in outer fold K (they are
never seen during tuning for that split).

Run from the repository root:  python scripts/validation/create_folds.py
"""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import FOLDS_PATH, N_INNER, N_OUTER, ROOT, SEED, load_data  # noqa: E402


def make_folds(y, groups, seed=SEED):
    n = len(y)
    outer = np.zeros(n, dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
    for k, (_, test) in enumerate(sgkf.split(np.zeros(n), y, groups), start=1):
        outer[test] = k
    inner = {}
    for k in range(1, N_OUTER + 1):
        col = np.full(n, np.nan)
        train = np.flatnonzero(outer != k)
        sgkf_in = StratifiedGroupKFold(n_splits=N_INNER, shuffle=True, random_state=seed + k)
        for j, (_, val) in enumerate(sgkf_in.split(np.zeros(len(train)), y[train], groups[train]), start=1):
            col[train[val]] = j
        inner[f"inner_fold_o{k}"] = col
    return outer, inner


def main():
    df, _, y, groups = load_data()
    outer, inner = make_folds(y, groups)
    folds = pd.DataFrame({"row_id": df["row_id"], "feature_group": groups, "is_phishing": y, "outer_fold": outer})
    for name, col in inner.items():
        folds[name] = pd.array(col, dtype="Int64")  # nullable int: blank for held-out rows
    FOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(FOLDS_PATH, index=False)

    summary = (folds.groupby("outer_fold")
               .agg(n_rows=("row_id", "size"), n_groups=("feature_group", "nunique"),
                    n_phishing=("is_phishing", "sum"), phishing_share=("is_phishing", "mean"))
               .reset_index())
    summary.to_csv(FOLDS_PATH.parent / "fold_summary.csv", index=False)

    meta = {
        "method": "sklearn.model_selection.StratifiedGroupKFold (outer and nested inner)",
        "seed_outer": SEED, "seed_inner": f"{SEED} + outer fold index",
        "n_outer": N_OUTER, "n_inner": N_INNER,
        "stratify_on": "is_phishing", "group_on": "feature_group (identical 30-predictor vectors)",
        "command": "python scripts/validation/create_folds.py",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
    }
    (FOLDS_PATH.parent / "folds_metadata.json").write_text(json.dumps(meta, indent=2))
    print(summary.to_string(index=False))
    print(f"Saved {FOLDS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
