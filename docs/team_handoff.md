# Handoff after Duvan's Stage 2

## Ready to use

- Data: `data/processed/phishing_audited.csv` (unchanged).
- Shared functions: `src/preprocessing.py`.
- Findings and motivated decisions: `docs/stage_2_eda.md`.
- Tables: `results/eda/`; four figures: `figures/eda/`.
- Report contribution: `report/sections/eda.tex`; integration shell: `report/main.tex` (incomplete final report).

From the repository root:

```python
from src.preprocessing import load_data, make_pipeline, assert_group_disjoint
from sklearn.linear_model import LogisticRegression
X, y, groups, row_ids = load_data()
# Unfitted objects only: Brian supplies the agreed training/evaluation splits.
full_model = make_pipeline(LogisticRegression(max_iter=2000, random_state=42))
single_model = make_pipeline(LogisticRegression(max_iter=2000, random_state=42),
                             features=['SSLfinal_State'])
# Before fitting a split: assert_group_disjoint(groups, train_idx, test_idx)
# Fit the entire pipeline using X.iloc[train_idx], y.iloc[train_idx].
```

This example does not select final hyperparameters or mandate logistic regression for single attributes. Agree those choices before running comparisons. In a parameter search, estimator parameters are prefixed with `model__`.

## Rushan — can start now

1. Read the audit and EDA. Use `X`'s 30 original columns for the primary descriptive PCA; do not accidentally pass target/group/ID metadata or the 68 one-hot columns.
2. Match Kaiser, broken stick and condition-number=10 definitions to the lectures. Explain standardisation and categorical-code limitations.
3. Prepare single-attribute experiment code using the pipeline's `features=[name]` option. Wait for Brian's shared folds and metric definitions before publishing those scores.
4. Supply results, figures, reproduction commands and report text. Add `report/sections/pca.tex` and `report/sections/single_attribute.tex` when ready, then include them in the integration shell via PR.

## Brian — next dependency for predictive work

1. Use `groups` for all outer and inner splits; validate no overlap, adequate class counts and exactly-once out-of-fold predictions for the chosen outer CV.
2. Document and save splits keyed by `row_id`; do not regenerate different folds for each model or for Rushan.
3. Agree primary/secondary metrics and freeze candidate models/search ranges. The full dataset has already been viewed in EDA: disclose this and avoid calling a later split an untouched test set.
4. Reuse the unfitted one-hot pipeline for a consistent primary comparison. If a method uses an alternative representation, label and justify it explicitly.
5. Supply per-fold scores, out-of-fold predictions, chosen parameters and a model-comparison section. Never select thresholds on outer evaluation labels.

## Duvan — completed and remaining

Completed: Stage 2 scripts, tables, figures, preprocessing interface, written contribution and this handoff. No need to wait before sharing these materials.

Remaining after teammates' work: reconcile numbers and terminology, integrate their sections, agree the final recommendation together, assemble final PDF/slides and rehearse. Do not mark the overall project complete or submit the integration shell as the final report.

## Collaborative review

The proposed one-hot baseline is ready for team review, not a claim that every alternative is invalid. Review the `eda-preprocessing` branch/PR, agree the protocol, then merge shared assets to `main`. Fetch/rebase your own branches after integration; do not duplicate or edit the raw files.

## Compile the integration draft

Open `report/main.tex` in a LaTeX editor, or run `cd report && tectonic main.tex` if Tectonic is installed. The Stage 2 sources compile successfully. Figures are generated in `figures/eda/`; the EDA script also refreshes matching copies under `report/images/eda/` so the LaTeX project is self-contained. No final submission PDF is claimed at this stage.
