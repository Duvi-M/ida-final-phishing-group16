# Stage 4 — Single-attribute classifiers

Rushan Khamatyarov · Group 16

The results use the saved [Stage 4 validation proposal](validation_protocol.md) from [PR #2](https://github.com/Duvi-M/ida-final-phishing-group16/pull/2). They are provisional while the team reviews that protocol.

## Method

We fit 30 separate logistic regressions, each using one original predictor from the audited UCI dataset. The shared pipeline one-hot encodes the predictor's declared categories. The positive class is phishing (`is_phishing=1`). Each experiment retains all 11,055 records and uses the same saved splits grouped by identical **full** predictor vectors.

For each of the five outer folds, we choose the inverse L2 regularization strength `C` from `{0.01, 0.1, 1, 10}` by mean ROC AUC across the five saved inner folds. Exact ties favor the smallest `C`. We refit the selected pipeline on the full outer training portion and score its holdout rows once. The baseline uses the outer training portion's phishing prevalence as a constant score.

We rank attributes by mean outer-fold ROC AUC and report the sample standard deviation across folds. Recall and false-positive rate use a fixed phishing probability threshold of 0.5. We average rates across outer folds and sum confusion counts across the out-of-fold predictions. The same folds make comparisons paired.

## Results

| Attribute | Mean ROC AUC ± SD | Phishing recall | False-positive rate | True positives | Missed phishing | False alarms |
|---|---:|---:|---:|---:|---:|---:|
| `SSLfinal_State` | 0.894 ± 0.015 | 85.7% | 8.6% | 4,197 | 701 | 527 |
| `URL_of_Anchor` | 0.876 ± 0.011 | 66.3% | 0.6% | 3,246 | 1,652 | 36 |
| `web_traffic` | 0.702 ± 0.014 | 69.2% | 29.8% | 3,391 | 1,507 | 1,833 |
| `having_Sub_Domain` | 0.697 ± 0.010 | 83.5% | 47.1% | 4,088 | 810 | 2,897 |
| `Links_in_tags` | 0.637 ± 0.012 | 48.7% | 25.5% | 2,387 | 2,511 | 1,569 |
| Training prevalence | 0.500 ± 0.000 | 0.0% | 0.0% | 0 | 4,898 | 0 |

![Eight highest-ranked predictors, with ROC AUC, recall and false-positive rate](../report/images/single_attribute/top_attributes.png)

`SSLfinal_State` had the highest ROC AUC in all five outer folds. At threshold 0.5, it caught 951 more phishing records than `URL_of_Anchor` and produced 491 more false alarms. `URL_of_Anchor` therefore offers a more selective flag at this threshold. Its stronger ranking quality than the other 28 attributes makes it a useful reference when the team compares complete models.

Seventeen single-attribute models flagged no records at 0.5. For example, `Prefix_Suffix` had mean ROC AUC 0.619 and zero recall at that threshold. A feature can rank phishing above legitimate records while assigning both low predicted probabilities. The full-data EDA had already inspected labels, so these outer folds should be interpreted as a grouped benchmark comparison. The source codes and error rates describe this historical dataset.

The [exploratory low-false-positive comparison](low_fpr_rules.md) tests whether combining the two strongest clues improves detection under a tight false-alarm budget.

## Reproduce

Install the pinned dependencies in `requirements.txt` and run from the repository root.

```sh
python scripts/single_attribute.py
```

- [Ranked comparison](../results/single_attribute/comparison.csv) includes all 30 predictors and the baseline, the mean and sample SD of each score, and pooled confusion counts.
- [Per-fold metrics and tuning](../results/single_attribute/fold_metrics.csv) includes the selected `C` and its mean inner ROC AUC, with those fields blank for the prevalence baseline.
- [Out-of-fold predictions](../results/single_attribute/oof_predictions.csv.gz) contains each of the 11,055 row IDs once for each attribute and once for the baseline. For example, `pandas.read_csv` reads the compressed CSV directly.
- [Provenance](../results/single_attribute/provenance.json) records the data and folds hashes, fold seed, threshold, model settings and package versions.
