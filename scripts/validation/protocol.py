"""Shared evaluation protocol (Stage 4) — single source of truth for every predictive experiment.

Import this module instead of re-implementing data loading, fold handling or metrics, so that
single-attribute models (Rushan) and complete models (Brian) are evaluated identically:

    import sys; sys.path.insert(0, "scripts/validation")
    from protocol import (load_data, load_folds, outer_splits, inner_splits,
                          compute_metrics, make_pipeline)

Data loading and the shared one-hot encoding come from Duvan's `src/preprocessing.py`
(Stage 2) and are re-exported here, so there is one loader and one encoding for everybody.

All constants below are part of the agreed protocol. Changing any of them changes the folds and
invalidates comparisons with results already produced: discuss in a pull request first.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.preprocessing import load_data as _load_shared  # noqa: E402  (Stage 2 loader, validates codes/target)
from src.preprocessing import make_pipeline, make_preprocessor  # noqa: E402,F401  re-exported shared encoding

DATA_PATH = ROOT / "data/processed/phishing_audited.csv"
FOLDS_PATH = ROOT / "results/validation/folds.csv"

# ---- Protocol constants -------------------------------------------------------------------------
SEED = 20261206          # single seed for fold generation; models record their own seeds separately
N_OUTER = 5              # outer folds: model comparison / reported performance
N_INNER = 5              # inner folds: hyperparameter tuning inside each outer training portion
THRESHOLD = 0.5          # fixed decision threshold for threshold-based metrics (never tuned on outer labels)
PRIMARY_METRIC = "roc_auc"

TARGET = "is_phishing"   # 1 = phishing (positive class), 0 = legitimate
GROUP = "feature_group"  # identical predictor vectors share a group; a group never crosses partitions


# ---- Data ---------------------------------------------------------------------------------------
def load_data(path: Path = DATA_PATH):
    """Return (df, X, y, groups) via the shared Stage 2 loader.

    X: DataFrame with exactly the 30 original predictors (schema order).
    y, groups: NumPy arrays aligned with X (positional indices from outer_splits apply to all).
    df: row_id, the 30 predictors, is_phishing and feature_group, for saving predictions.
    """
    X, y, groups, row_ids = _load_shared(path)
    assert X.shape[1] == 30, f"expected 30 predictors, found {X.shape[1]}"
    assert row_ids.tolist() == list(range(1, len(X) + 1)), "row_id must be 1..n in file order"
    df = pd.concat([row_ids, X, y, groups], axis=1)
    return df, X, y.to_numpy(), groups.to_numpy()


def load_folds(path: Path = FOLDS_PATH) -> pd.DataFrame:
    """Saved fold assignments keyed by row_id (same order as the data file)."""
    folds = pd.read_csv(path)
    assert folds["row_id"].tolist() == list(range(1, len(folds) + 1))
    return folds


def outer_splits(folds: pd.DataFrame):
    """Yield (k, train_idx, test_idx) as positional indices for outer folds k = 1..N_OUTER."""
    for k in sorted(folds["outer_fold"].unique()):
        test = np.flatnonzero(folds["outer_fold"].to_numpy() == k)
        train = np.flatnonzero(folds["outer_fold"].to_numpy() != k)
        yield int(k), train, test


def inner_splits(folds: pd.DataFrame, k: int):
    """Inner CV for outer fold k, usable as sklearn's `cv=` on the outer TRAINING rows only.

    Returns a list of (fit_idx, val_idx) positions *relative to the outer training subset*
    (i.e. aligned with X.iloc[train_idx]), which is what GridSearchCV expects.
    """
    inner = folds.loc[folds["outer_fold"] != k, f"inner_fold_o{k}"].to_numpy()
    assert not np.isnan(inner).any(), "every outer-training row must have an inner fold"
    return [(np.flatnonzero(inner != j), np.flatnonzero(inner == j)) for j in sorted(np.unique(inner))]


# ---- Metrics ------------------------------------------------------------------------------------
def compute_metrics(y_true, score, threshold: float = THRESHOLD) -> dict:
    """All agreed metrics for one evaluation partition.

    y_true: 0/1 with 1 = phishing.  score: estimated P(phishing) (or any score where higher
    means more suspicious; probability-based metrics are then NaN-free only for probabilities).
    """
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=float)
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    is_prob = bool(np.all((score >= 0) & (score <= 1)))
    clipped = np.clip(score, 1e-15, 1 - 1e-15)
    return {
        # threshold-free (ranking) — primary metric first
        "roc_auc": roc_auc_score(y_true, score),
        "average_precision": average_precision_score(y_true, score),
        # at the fixed threshold
        "recall_phishing": recall_score(y_true, pred, zero_division=0),        # detection rate, TP/(TP+FN)
        "precision_phishing": precision_score(y_true, pred, zero_division=0),  # TP/(TP+FP)
        "f1_phishing": f1_score(y_true, pred, zero_division=0),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else np.nan,       # false alarms on legitimate sites
        "specificity": float(tn / (fp + tn)) if (fp + tn) else np.nan,
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "mcc": matthews_corrcoef(y_true, pred),
        "accuracy": accuracy_score(y_true, pred),
        # probability quality (only meaningful when score is a probability)
        "brier": brier_score_loss(y_true, score) if is_prob else np.nan,
        "log_loss": log_loss(y_true, clipped, labels=[0, 1]) if is_prob else np.nan,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "n": int(len(y_true)),
    }
