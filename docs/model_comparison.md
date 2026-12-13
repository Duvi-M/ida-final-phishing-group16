# Stage 5 — Complete-model tuning and comparison

Owner: Brian Ariel Minta Gomez. Uses the Stage 4 protocol ([validation_protocol.md](validation_protocol.md)) unchanged.
Walkthrough with figures: `notebooks/brian_model_comparison.ipynb`. Report section: `report/sections/brian_models.tex`.

## What was done

- Models: L2 logistic regression, decision tree, random forest (300 trees), histogram gradient boosting, plus the prior baseline. All use the shared one-hot `make_pipeline` (68 indicators) on all 30 attributes.
- Tuning: `GridSearchCV` on each outer training portion, using the saved inner grouped folds and scoring by ROC AUC. The refitted best model scores the outer fold once. Model seed `20261206`.
- Grids (fixed before any evaluation):

| Model | Grid |
|---|---|
| Logistic regression | C ∈ {0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30} |
| Decision tree | max_depth ∈ {4, 6, 8, 12, 16, None} × min_samples_leaf ∈ {1, 5, 20} |
| Random forest | max_features ∈ {sqrt, 0.3, 0.5} × min_samples_leaf ∈ {1, 3, 10} |
| Gradient boosting | learning_rate ∈ {0.03, 0.1, 0.3} × max_iter ∈ {100, 300} × max_leaf_nodes ∈ {15, 31}; early stopping off (its random split ignores groups) |

## Results (5 outer folds, mean ± SD; threshold 0.5)

| Model | ROC AUC | Recall | FPR | MCC | Accuracy | ΔAUC vs best (paired) |
|---|---:|---:|---:|---:|---:|---:|
| Gradient boosting | **0.9937 ± 0.0025** | 0.957 | 0.041 | 0.915 | 0.958 | — |
| Random forest | 0.9927 ± 0.0028 | 0.948 | 0.041 | 0.907 | 0.954 | −0.0010 ± 0.0009 (0/5 folds better) |
| Logistic regression | 0.9860 ± 0.0044 | 0.920 | 0.047 | 0.875 | 0.938 | −0.0077 ± 0.0025 (0/5) |
| Decision tree | 0.9800 ± 0.0058 | 0.918 | 0.060 | 0.859 | 0.930 | −0.0137 ± 0.0043 (0/5) |
| Baseline (prior) | 0.5000 | 0 | 0 | 0 | 0.557 | −0.494 |

Pooled out-of-fold errors (FN = missed phishing, of 4,898; FP = false alarms, of 6,157): boosting 211 / 254, forest 256 / 251, logistic 394 / 288, tree 403 / 366.

**Conclusion for Stage 6:** gradient boosting is best by the pre-agreed primary metric, and the random forest is practically tied with it (a difference of 0.001 AUC, with less tuning sensitivity). Both clearly beat the linear model and the single tree, mainly by missing about half as many phishing sites. The inner−outer AUC gap is below 0.001 for every model.

Caveats: the ensembles' chosen settings lie at the edge of their grids. The 0.5 threshold is not tuned to a review capacity; any operating point must be chosen inside the training data. Scores describe the historical benchmark only.

## Reproduce

```sh
python scripts/models/run_models.py      # ~8 min on 8 CPU cores; writes results/models/
jupyter nbconvert --to notebook --execute --inplace notebooks/brian_model_comparison.ipynb   # figures
```

Outputs in `results/models/`: `per_fold_metrics.csv` (metrics and chosen hyperparameters per fold), `oof_predictions.csv` (row_id, outer_fold, y_true, p_phishing, y_pred), `inner_cv_results.csv`, `summary.csv`, `paired_auc.csv`, `pooled_confusion.csv`, `run_metadata.json` (grids, seeds, versions, runtime).
