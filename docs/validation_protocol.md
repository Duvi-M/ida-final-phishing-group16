# Stage 4 — Shared validation protocol (proposal for team review)

Owner: Brian Ariel Minta Gomez. Reviewers: Duvan Mendoza, Rushan Khamatyarov.
Status: **draft, needs approval before anyone reports model scores.** No model has been compared yet.

This document fixes *how* every predictive experiment in the project is evaluated, so that the
single-attribute classifiers (Stage 4, Rushan) and the complete models (Stage 5, Brian) can be
compared fairly. Code: `scripts/validation/`. Walkthrough with figures:
`notebooks/brian_validation_protocol.ipynb`. Report section: `report/sections/brian_validation.tex`
(included in `report/main.tex`).

## 1. Data, inputs and target

- Data: `data/processed/phishing_audited.csv` (11,055 rows, unchanged from Stage 1).
- **X** = exactly the 30 original predictors. `row_id`, `Result`, `is_phishing`, `feature_group` are never inputs.
- **y** = `is_phishing` (1 = phishing = positive class, 0 = legitimate).
- All rows are kept, including repeated vectors and the 64 groups with conflicting labels.
- Always load through `protocol.load_data()` so everyone uses the same columns in the same order. It wraps Duvan's Stage 2 loader (`src/preprocessing.load_data`), which also validates every code against the ARFF schema and the target mapping.
- **Shared encoding (agreed in Stage 2, `docs/stage_2_eda.md`):** one-hot indicators for all 30 attributes with the declared ARFF categories (68 columns), no reference category dropped, no scaling. Use `make_pipeline(estimator)` (or `make_pipeline(estimator, features=[name])` for single-attribute models), re-exported by `protocol.py`. Hyperparameters are then prefixed `model__`. A method that uses another representation must label and justify it.

## 2. Why the split must be group-aware

Only 5,785 of the 11,055 predictor vectors are distinct. With an ordinary stratified 5-fold split,
**about 65% of test rows have an identical predictor vector in the training set** (computed in the
notebook, range 64–66% over the five folds). A model could then score well by memorising
vectors, and the reported performance would say little about new websites. We therefore treat each
`feature_group` (one distinct 30-predictor vector) as an indivisible unit: a group is in training or
in evaluation, never both. This is a conservative choice; identical vectors are not proven to be the
same site (Stage 1, §Completeness).

## 3. Split design: nested, stratified, grouped cross-validation

| Element | Choice |
|---|---|
| Splitter | `sklearn.model_selection.StratifiedGroupKFold` (shuffle = True) |
| Outer loop | 5 folds, seed `20261206`. Used **only** to estimate and compare performance |
| Inner loop | 5 folds within each outer training portion, seed `20261206 + k` for outer fold k. Used **only** for hyperparameter tuning |
| Groups | `feature_group` |
| Stratification | `is_phishing` |
| Saved file | `results/validation/folds.csv` keyed by `row_id` |

`folds.csv` columns: `row_id, feature_group, is_phishing, outer_fold, inner_fold_o1 … inner_fold_o5`.
`inner_fold_oK` is blank for the rows of outer fold K, so those rows cannot influence tuning for that split.

Resulting outer folds (`results/validation/fold_summary.csv`):

| Outer fold | Rows | Groups | Phishing | Phishing share |
|---:|---:|---:|---:|---:|
| 1 | 2,208 | 1,160 | 978 | 44.29% |
| 2 | 2,214 | 1,166 | 981 | 44.31% |
| 3 | 2,210 | 1,158 | 979 | 44.30% |
| 4 | 2,214 | 1,149 | 981 | 44.31% |
| 5 | 2,209 | 1,152 | 979 | 44.32% |

Why 5 outer folds: each evaluation fold has ~2,200 rows (~980 phishing), enough for stable per-fold
metrics, while training still uses 80% of the data. A single hold-out set would give one noisy
number and no estimate of variation. Why nested: tuning on the same folds that are used for
reporting optimistically biases the reported score.

## 4. Leakage checks (`scripts/validation/validate_folds.py`)

The validator recomputes identity from raw predictor values (it does not trust `feature_group`) and fails if any check fails:

1. `folds.csv` aligns with the data file row by row (`row_id`, label, group).
2. Each group corresponds to exactly one predictor vector and vice versa.
3. Every row has exactly one outer fold; fold labels are 1..5.
4. For the outer split and all 5 inner splits: no group **and** no identical predictor vector appears on both sides.
5. Every fold contains both classes; phishing share within ±2 percentage points of the overall share; fold size within ±10% of n/K.
6. Rows held out in outer fold K have no inner fold for K; every outer-training row has one.
7. All 64 conflicting-label groups stay inside a single outer fold.
8. Regenerating with the recorded seed reproduces `folds.csv` exactly.

Current result: **PASS** (`results/validation/validation_checks.json`). Largest deviation of a fold's phishing share from the overall share: 0.013 percentage points (outer).

## 5. Metrics

Positive class = phishing. All metrics are computed by `protocol.compute_metrics(y_true, p_phishing)`, never re-implemented.

**Primary metric: ROC AUC** (area under the ROC curve), computed on each outer evaluation fold and summarised as mean ± standard deviation over the 5 folds. It is also the scoring criterion for inner-loop tuning.

Why ROC AUC: the intended use is to *rank* websites by suspicion for further review. The operating
threshold depends on how many false alarms reviewers can handle, which we do not know. ROC AUC
measures ranking quality across all thresholds, is not distorted by the modest imbalance (44% / 56%),
and works for single-attribute models with only 2–3 distinct scores. It equals the probability that a
randomly chosen phishing record is scored above a randomly chosen legitimate one. A constant
predictor scores 0.5.

**Secondary metrics** (reported, never used to pick the winner after the fact):

| Metric | Meaning in this problem |
|---|---|
| Average precision (PR AUC) | Ranking quality focused on the phishing class |
| Recall (phishing) = TP/(TP+FN) | Share of phishing sites detected; 1 − recall = missed phishing |
| False positive rate = FP/(FP+TN) | Share of legitimate sites wrongly flagged (false alarms) |
| Precision (phishing) = TP/(TP+FP) | Share of flags that are really phishing |
| F1 (phishing), MCC, balanced accuracy | Single-number summaries at the threshold |
| Accuracy | Reported for comparison; majority baseline is 55.7% |
| Brier score, log loss | Quality of predicted probabilities |
| Confusion matrix (TP, FP, TN, FN) | Per fold and pooled out-of-fold |

**Threshold:** threshold-based metrics use a fixed threshold of 0.5 on the predicted phishing
probability. Thresholds are never chosen using outer-fold labels. If a different operating point is
studied in Stage 6, it must be chosen inside the training portion (e.g. on inner out-of-fold
predictions) and reported as a separate analysis.

**Reference baseline:** a constant predictor equal to the training-fold phishing rate (ROC AUC 0.5,
recall 0, accuracy ≈ 55.7%). Every model must be compared against it.

## 6. Rules for experiments that use these folds

1. Load data with `load_data()` and folds with `load_folds()`; iterate with `outer_splits()`.
2. Fit **everything** learned from data (encoding, any scaling, feature selection, PCA, hyperparameters) inside the outer training portion only, by wrapping the model in `make_pipeline`.
3. Tune with `GridSearchCV(..., cv=inner_splits(folds, k), scoring="roc_auc")` on `X.iloc[train]`; never pass the outer test rows.
4. Single-attribute models reuse the same full-feature folds; they must not regroup by the single column.
5. Save, per experiment: per-fold metrics (`compute_metrics` output + fold id), out-of-fold predictions with `row_id`, `outer_fold`, `y_true`, `p_phishing`, `y_pred`, chosen hyperparameters per fold, seeds, package versions and the command used.
6. Report mean ± SD over outer folds; compare models fold by fold (same folds ⇒ paired differences).
7. Do not modify `folds.csv`. If the protocol must change, open a PR, regenerate, re-validate and rerun all experiments.

Minimal usage:

```python
import sys; sys.path.insert(0, "scripts/validation")
from protocol import load_data, load_folds, outer_splits, inner_splits, compute_metrics, make_pipeline
df, X, y, groups = load_data(); folds = load_folds()
pipeline = make_pipeline(LogisticRegression(max_iter=2000))   # shared one-hot encoding + model
grid = {"model__C": [0.01, 0.1, 1, 10]}
for k, train, test in outer_splits(folds):
    search = GridSearchCV(pipeline, grid, cv=inner_splits(folds, k), scoring="roc_auc")
    search.fit(X.iloc[train], y[train])
    p = search.predict_proba(X.iloc[test])[:, 1]
    metrics = compute_metrics(y[test], p)
```

## 7. Reproduce

```sh
conda activate ml-env            # or any env with requirements.txt installed
python scripts/validation/create_folds.py
python scripts/validation/validate_folds.py
```

Versions used: Python 3.11, numpy 2.4.6, pandas 3.0.6, scikit-learn 1.9.1 (recorded in `results/validation/folds_metadata.json`).

## 8. Limitations

- Grouping only removes **exact** duplicates; near-identical vectors (differing in one code) can still cross folds. There are no domains or timestamps to support stricter or chronological splits.
- Cross-validation on a historical benchmark estimates performance on data like this benchmark, not on today's phishing campaigns.
- The 64 conflicting-label groups put a ceiling on achievable accuracy; they are kept, not repaired.
- Stage 2 EDA inspected the full labelled dataset, so the outer folds are **not an untouched holdout**. Nested CV prevents leakage through tuning, not through earlier analyst exposure. To limit adaptive choices, model candidates, search ranges and metrics are fixed before any model is evaluated, and this is disclosed in the report.

## Questions for reviewers

1. Agree on ROC AUC as the primary metric (alternative considered: MCC or F1 at threshold 0.5, rejected because they depend on an unknown operating threshold)?
2. Agree on 5 × 5 nested CV (alternative: repeated outer CV, more runtime for little extra information)?
3. ~~Which encoding should be shared?~~ **Resolved:** Duvan's one-hot `make_pipeline` from Stage 2 (PR #1).
