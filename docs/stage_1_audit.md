# Stage 1 — Data audit and decisions

Audit date: 3 December 2026. All counts below are computed, not copied from the catalogue.

## Source and scope

The approved UCI Phishing Websites dataset (ID 327) contains 11,055 rows and 30 predictors in `Training Dataset.arff`. UCI's archive also includes `.old.arff`; it is not combined with the main data. Preserve raw files and their SHA-256 checksums in `results/provenance.json`.

The task is binary classification on historical, pre-extracted site characteristics. A useful model would help flag suspicious sites for further review. This project will not claim to implement real-time extraction or to prove effectiveness on current websites.

## Label and attribute interpretation

Original `Result=-1` denotes phishing, and `Result=1` legitimate. Add `is_phishing=1` for phishing, 0 otherwise, so recall and precision consistently refer to the threat class. Preserve the original target for traceability. UCI's downloaded ARFF specifies allowed numeric codes but not their human-readable target meaning; the mapping is corroborated by the published study linked in `sources.md`. Do not infer class meaning from class frequency alone.

There are 22 binary and 8 ternary predictors, not 30 continuous measurements. Their values match each attribute's ARFF declaration. In particular, `Redirect` uses 0/1; zero is a valid category, not missing data. Refer to the official feature document for feature-specific meanings, thresholds and historical assumptions. Integer storage does not establish equal distances between categories.

## Completeness and repetition

No missing values, illegal codes or constant predictor columns were found. No imputation is justified at this stage.

- 6,157 legitimate records and 4,898 phishing records: modest class imbalance, not a reason to automatically oversample.
- Always predicting legitimate yields 55.69% accuracy; it detects none of the phishing records.
- 5,206 full-row repetitions beyond the first copy.
- 5,785 unique predictor vectors, with 5,270 repeated predictor rows beyond the first copy.
- 7,884 rows belong to repeated predictor groups (this includes each group's first member).
- 64 predictor groups contain both target labels, involving 357 rows.

These are feature collisions, not proof of duplicated website identities or annotation mistakes. The coarse representation may map different sites to the same vector. Without original domains or collection timestamps we cannot resolve their identities or establish a chronological evaluation.

## Decisions for subsequent stages

1. Retain all original observations, values and order. Do not repair conflicting labels using majority votes.
2. Group identical **predictor vectors** using `feature_group`, which never includes the target. Future train/validation/test splits must not divide a group.
3. Plan stratified group-aware validation, with tuning inside the training portion and common splits across models. Confirm fold feasibility and class counts before training.
4. Consider a separately reported unique-vector sensitivity analysis later, rather than silently changing the primary dataset.
5. Keep `row_id`, `feature_group`, `Result` and `is_phishing` out of X. Scaling, encoding choices and any predictive PCA will be fitted inside training folds.
6. No models or final choice of primary metric yet. Analyse false negatives and false positives and justify the selected measure in the evaluation stage.

## Limits already visible

The benchmark is historical; some features depend on third-party lookups and old reputation signals. Having these supplied features does not establish that they can all be computed cheaply or reliably today. No timestamps/domains are supplied for leakage control beyond exact feature grouping. Future performance on new campaigns remains unverified.

## Completed checks

The audit enforces 11,055 × 31 source dimensions, validates every value against the ARFF schema, confirms target labels, checks all raw checksums, and verifies that CSV round-tripping preserves the original 31 columns and row order. Group identifiers are validated to contain only one unique predictor vector. No model scores are claimed in this stage.
