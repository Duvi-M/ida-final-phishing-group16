# Phishing Website Detection Using Machine Learning

**Skoltech — Intelligent Data Analysis, Final Project, Group 16**

- Duvan Mendoza
- Rushan Khamatyarov
- Brian Ariel Minta Gomez

## Team responsibilities — start here

The following division covers **Stages 2–7**. Stages 1 and 2 are complete; Duvan's final report-integration duties remain pending the other contributions. Each owner is responsible for reproducible code, results, a short English explanation, and slides for their contribution. Coordinate any reassignment with the team before duplicating work.

| Owner | Stages and scope | Required outputs | Dependencies / branch |
|---|---|---|---|
| **Duvan Mendoza** | **Stage 2:** exploratory analysis and motivated preprocessing. Coordinate report integration. | Class-conditional plots, data-quality interpretation, documented encoding decisions, reproducible EDA script/notebook, data/preprocessing section. | Can start now. Branch: `eda-preprocessing`. Agree preprocessing choices with Brian and Rushan before model comparisons. |
| **Rushan Khamatyarov** | **Stage 3:** PCA dimension estimation using **Kaiser, broken stick, and condition number with constant 10**, following the course definitions. **Stage 4:** classifiers using each of the **30 attributes individually**. | PCA dimension table and explanatory plots; per-fold single-attribute results and comparison table; methods/results text. | Descriptive PCA can start now. Predictive evaluation must use Brian's agreed common folds and metrics. Branch: `pca-single-attribute`. |
| **Brian Ariel Minta Gomez** | **Stage 4:** design and verify the shared validation protocol and metrics. **Stage 5:** tune and compare **at least three complete models**. Initial candidates: logistic regression, decision tree, random forest, gradient boosting. | Saved common fold assignments, leakage checks, justified metrics, tuning protocol, selected hyperparameters, per-fold scores and out-of-fold predictions/confusion matrices. | Start with the shared evaluation protocol so Rushan can reuse it. Branch: `models-validation`. |
| **All three** | **Stage 6:** interpret results and agree the final recommendation. **Stage 7:** English report and presentation. | Explain model trade-offs, false alarms, missed phishing and limitations; integrate LaTeX report and slides; rehearse 15 minutes plus questions. | Duvan integrates the report; Rushan checks definitions/formulas; Brian reconciles numerical results. Each member writes and reviews their own section. |

### Work order and handoffs

1. **Start in parallel:** Duvan explores the data, Rushan checks the course PCA rules and prepares descriptive PCA, and Brian designs group-aware validation.
2. **Agree the evaluation protocol before reporting model scores:** Brian documents the split strategy, seeds, primary/secondary metrics and tuning procedure in a pull request. Both teammates review it. Save fold assignments keyed by `row_id`; all predictive comparisons must reuse them.
3. **Run comparable experiments:** Rushan evaluates single-attribute classifiers; Brian evaluates complete models. Share the same preprocessing conventions wherever appropriate. Document any method-specific differences.
4. **Integrate evidence:** each owner submits code, generated results, useful figures, and a short explanation of what was done, why, and what the results mean.
5. **Review and rehearse:** agree the recommendation together, reconcile report and slides, and divide speaking time approximately equally (about five minutes each).

The PCA dimension analysis is a required descriptive exercise. It does **not** automatically imply that all models must use PCA. Any PCA used for prediction must be fitted inside training folds.

### Shared data and evaluation rules

- Use `data/processed/phishing_audited.csv`. Preserve `data/raw/` unchanged.
- **X:** exactly the 30 original predictor columns. **y:** `is_phishing`, where **1 = phishing**, **0 = legitimate**. Exclude `Result`, `is_phishing`, `row_id`, and `feature_group` from X.
- Keep identical predictor vectors together using `feature_group`; a group must never cross training and validation/test partitions. This also applies to single-attribute models: reuse the full-feature group assignments.
- Do not silently drop repeated rows, remove conflicting labels, or overwrite them by majority vote. Any sensitivity analysis must be separately named and explained.
- Fit encoding parameters, scaling, feature selection, imputation if introduced, and predictive PCA **only on training data**. Hyperparameter tuning must stay inside the training portion of each outer evaluation split.
- Use common folds and agreed metric definitions. Select the primary metric based on the problem, not whichever metric makes a model look best. Do not select thresholds on outer evaluation labels.
- Keep row identifiers with predictions and save per-fold results. Record seeds, parameters, package versions, and the command needed to reproduce each experiment.
- Explain terminology and transformations. Include figures because they demonstrate findings; do not claim historical benchmark performance proves current real-world effectiveness.

### GitHub collaboration

The repository is public for reading and cloning. **Public visibility does not grant push access.** Teammates need collaborator access from the repository owner, or can work through a fork and pull request. The branch names below are agreed working names; they are not pre-created remote branches.

```sh
git clone https://github.com/Duvi-M/ida-final-phishing-group16.git
cd ida-final-phishing-group16
git switch -c YOUR_BRANCH
# Work, run the relevant checks, then commit your files.
git add PATH_TO_YOUR_FILES
git commit -m "Describe the completed change"
git push -u origin YOUR_BRANCH
```

Replace `YOUR_BRANCH` with your branch from the table and `PATH_TO_YOUR_FILES` with your actual files. If using a fork, clone/push to your fork instead. Open a pull request against `main` and ask another teammate to review it; avoid pushing directly to `main` for collaborative work. Do not commit credentials, virtual environments or unrelated personal/course files.

Suggested locations for new work (create as needed):

| Contribution | Location |
|---|---|
| Reproducible code | `scripts/` (optional exploratory notebooks in `notebooks/`) |
| Shared fold assignments and evaluation specification | `results/splits/` and `docs/evaluation_protocol.md` |
| EDA, PCA, single-attribute and complete-model results | `results/eda/`, `results/pca/`, `results/single_attribute/`, `results/models/` |
| Figures | `figures/` with descriptive filenames |
| Explanations for integration | `docs/` |
| Final LaTeX report and slides | `report/` and `slides/` |

**A contribution is ready for review when:** it runs from a fresh clone using documented dependencies, preserves the common data/evaluation rules, includes its generated results, and explains its findings in English. New model dependencies must be added to `requirements.txt` by the contributor introducing them.

## Current status

The dataset audit and exploratory analysis are complete. This integration
branch brings together the PCA analysis, the shared validation protocol, the
single-attribute experiments, and the complete-model comparison. The predictive
results are provisional while the team reviews the validation protocol.

Start with the [plain-English overview of Stages 3 and 4](WORK_OVERVIEW.md),
the [Stage 2 handoff](docs/team_handoff.md), or the [EDA findings](docs/stage_2_eda.md).

To regenerate Stage 2:

```sh
python scripts/eda.py
python scripts/verify_stage2.py
```

![Stage 2 overview](figures/eda/data_overview.png)

Shared unfitted preprocessing factories are in `src/preprocessing.py`; English LaTeX integration sources are in `report/`. The report draft integrates the data audit, exploration, PCA, shared validation and both model comparisons. The team recommendation is pending.

The project asks whether the 30 supplied website characteristics can distinguish phishing from legitimate sites in the UCI benchmark. The intended application is supporting suspicious-site review; deployment usefulness must be assessed separately from historical benchmark accuracy. These records are already encoded feature vectors, not raw URLs for a live scanner.

### Verified data

| Check | Result |
|---|---:|
| Observations | 11,055 |
| Predictors | 30 (22 binary, 8 ternary) |
| Phishing (`Result=-1`) | 4,898 (44.31%) |
| Legitimate (`Result=1`) | 6,157 (55.69%) |
| Missing cells / constant predictors | 0 / 0 |
| Unique predictor vectors | 5,785 |
| Repeated full rows beyond first occurrence | 5,206 |
| Repeated predictor rows beyond first occurrence | 5,270 |
| Predictor groups containing both classes | 64 (357 records) |

Repeated vectors need not represent the same original website: the released features are coarse codes and contain no domain identifiers. Nevertheless, keeping identical vectors together in evaluation is a conservative safeguard against overlap. The original rows are retained; conflicting labels are neither relabelled nor silently deleted.

**Stage 4 shared validation protocol (draft for review):** [docs/validation_protocol.md](docs/validation_protocol.md), folds in `results/validation/folds.csv`, shared helpers in `scripts/validation/protocol.py`, walkthrough in `notebooks/brian_validation_protocol.ipynb`, report section in `report/sections/brian_validation.tex`. Reproduce with `python scripts/validation/create_folds.py && python scripts/validation/validate_folds.py`.

**Stage 3 PCA:** See the [PCA analysis and robustness checks](docs/stage_3_pca.md) and [component counts](results/pca/dimensions.csv). Reproduce with `python scripts/pca.py`.

**Stage 4 single-attribute classifiers:** See the [methods and results](docs/stage_4_single_attribute.md) and [full attribute ranking](results/single_attribute/comparison.csv). Reproduce with `python scripts/single_attribute.py` after installing the pinned requirements.

**Stage 5 complete-model comparison:** [docs/model_comparison.md](docs/model_comparison.md). Four tuned models were compared on the shared nested grouped folds. Gradient boosting has ROC AUC 0.9937 ± 0.0025 and the random forest 0.9927 ± 0.0028 (practically tied); logistic regression has 0.9860 and the decision tree 0.9800 (baseline 0.5). Results are in `results/models/`, the walkthrough is `notebooks/brian_model_comparison.ipynb` and the report section is `report/sections/brian_models.tex`. Reproduce with `python scripts/models/run_models.py`.

See [Stage 1 findings and decisions](docs/stage_1_audit.md), [problem and project plan](docs/project_plan.md), and [sources](docs/sources.md).

## Reproduce Stage 1

Python 3.11+ with NumPy, pandas and SciPy is needed. The versions used for the audit are recorded in `results/provenance.json`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/audit_data.py
python scripts/verify_stage1.py
```

The download script reuses the archived original data and checks its recorded hash. The audit checks dimensions, allowed values, original row order and values after CSV serialization, and grouping consistency.

## Files

- `data/raw/`: unmodified UCI archive, extracted files and metadata. Only `Training Dataset.arff` is analysed; `.old.arff` is a preserved legacy file, not extra training data.
- `data/processed/phishing_audited.csv`: original 31 columns plus `row_id`, `is_phishing` and `feature_group`.
- `results/`: audit, provenance/hashes, per-column codes and frequencies, duplicate and conflict groups.
- `docs/`: scope, decisions and official feature-document text extraction (including formula text; consult original DOCX for layout).
- `scripts/`: reproducible download and audit.

**Model inputs must use only the 30 original predictor columns.** Exclude `Result`, `is_phishing`, `row_id` and `feature_group`. The positive class is phishing (`is_phishing=1`). The processed CSV itself involves no imputation, scaling, PCA or resampling; all model fitting happens inside the validation folds.

## Deliverables

Presentation: 15 minutes plus 5 minutes for questions, on the assigned date (14 or 17 December 2026). Canvas report: **PDF**, due 20 December 2026 at 23:59. The repository is a collaboration/reproducibility resource, not a substitute for the PDF.

## Attribution

Mohammad, R. & McCluskey, L. (2012). *Phishing Websites*. UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C51W2X. UCI lists the dataset under CC BY 4.0: https://creativecommons.org/licenses/by/4.0/ . Original files are preserved; the derived CSV adds metadata and an explicit binary target mapping without altering predictor values.
