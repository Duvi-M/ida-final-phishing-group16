# Phishing Website Detection Using Machine Learning

**Skoltech — Intelligent Data Analysis, Final Project, Group 16**

- Duvan Mendoza
- Rushan Khamatyarov
- Brian Ariel Minta Gomez

## Current status: Stage 1 completed

This repository currently contains a reproducible dataset audit, **not trained models or final performance claims**.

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

**Model inputs must use only the 30 original predictor columns.** Exclude `Result`, `is_phishing`, `row_id` and `feature_group`. The positive class is phishing (`is_phishing=1`). No imputation, scaling, PCA, resampling, model fitting or hyperparameter search has yet been performed.

## Deliverables

Presentation: 15 minutes plus 5 minutes for questions, on the assigned date (14 or 17 December 2026). Canvas report: **PDF**, due 20 December 2026 at 23:59. The repository is a collaboration/reproducibility resource, not a substitute for the PDF.

## Attribution

Mohammad, R. & McCluskey, L. (2012). *Phishing Websites*. UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C51W2X. UCI lists the dataset under CC BY 4.0: https://creativecommons.org/licenses/by/4.0/ . Original files are preserved; the derived CSV adds metadata and an explicit binary target mapping without altering predictor values.
