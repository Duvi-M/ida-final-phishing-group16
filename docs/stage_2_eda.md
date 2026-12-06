# Stage 2 — Exploratory analysis and motivated preprocessing

**Owner: Duvan Mendoza. Status: complete for handoff; report integration continues after teammates' results.**

## What was analysed?

All 11,055 original rows and 30 predictors are retained. The class proportions are 55.69% legitimate and 44.31% phishing. No missing values or constant predictors require correction. Features are already binary/ternary category codes, not measured URL lengths or certificate ages. In particular, zero is a legitimate category, not a missing-value marker.

![Class balance and feature overlap](../figures/eda/data_overview.png)

There are 3,171 records whose predictor vector occurs only once, 7,527 in repeated groups with consistent labels, and 357 in conflicting-label groups. These categories are mutually exclusive and sum to 11,055. The 3,171 figure is **not** the number of unique vectors overall (5,785). Identical vectors must stay together in validation; neither identity of websites nor annotation errors can be inferred from these coarse features alone.

## What differs between classes?

Percentages are normalised within each class, avoiding an artificial advantage for the larger legitimate class. The full table covers all 30 predictors and every declared category: `results/eda/class_conditional_frequencies.csv`.

![Six descriptive differences](../figures/eda/key_attribute_distributions.png)

The six panels are selected **for illustration only** using total variation distance:

`TV = 0.5 × sum over categories |P(category | legitimate) − P(category | phishing)|`.

TV ranges from 0 (identical category distributions) to 1 (no overlap). It describes observed separation, not cross-validated classifier performance. The ranking does not remove any predictors or replace Rushan's required single-attribute experiments.

| Attribute | TV | Interpretation of the source feature |
|---|---:|---|
| `SSLfinal_State` | 0.771 | Historical rule combining HTTPS/certificate properties; not merely HTTPS presence. |
| `URL_of_Anchor` | 0.657 | Rule concerning anchor destinations and abnormal links. |
| `web_traffic` | 0.395 | Historical traffic-ranking category. |
| `having_Sub_Domain` | 0.364 | Domain/subdomain structure category. |
| `Request_URL` | 0.251 | Whether embedded resources are associated with external domains. |
| `Prefix_Suffix` | 0.238 | Rule about hyphenated domain prefixes/suffixes. |

For `SSLfinal_State`, code +1 appears in 91.44% of legitimate records but 14.31% of phishing records. For `URL_of_Anchor`, code −1 appears in 66.27% of phishing records but 0.58% of legitimate records. These differences justify evaluating individual features and combined models, not assuming any single rule is sufficient or currently reliable. Exact original codes are shown to avoid imposing universal semantic labels on all features.

![Complete category overview](../figures/eda/all_attribute_distributions.png)

The heatmap rounds percentages to whole numbers; a displayed 0 can mean a small nonzero fraction. Blank cells mean a category is absent from the source schema, **not missing data**. Values within each feature/class block sum to 100% before rounding.

## Do predictors overlap in information?

![Categorical predictor association](../figures/eda/predictor_associations.png)

Cramér's V summarises association between categorical predictors without assuming equal spacing between their codes:

`V = sqrt(χ² / (n × min(r−1, c−1)))`,

where `χ²` compares observed contingency-table counts with counts expected under independence; `r` and `c` are category counts. We use uncorrected Pearson χ² and report descriptive V, not significance tests. Repeated records mean observations should not be treated as independent evidence for p-values.

The strongest pair is `Favicon` / `popUpWidnow` (V=0.940), followed by `Shortining_Service` / `double_slash_redirecting` (V=0.843). This suggests overlapping information, but does not prove redundancy or justify deleting variables. All 30 remain available; PCA and regularised/ensemble models can investigate structure further. Cramér's V is nonlinear categorical association and is not the eigenvalue-based linear dimension required in the PCA stage.

## Preparation decisions

| Decision | Motivation and implementation |
|---|---|
| Retain every original row and predictor | Preserve the approved benchmark; no unsupported label repair or removal of difficult cases. |
| Positive class = phishing | Keep `is_phishing=1` consistent for precision, recall and F1. Original `Result` is metadata, never a predictor. |
| No imputation | No missing values are present. |
| One-hot representation for primary classifier comparisons | Treat codes as categories, avoiding an unjustified linear distance between −1, 0 and +1. The declared 22 binary and 8 ternary attributes yield 68 indicators. |
| Keep all one-hot categories | No arbitrary reference category for penalised models. Use regularised logistic regression; this full indicator design is not intended for unregularised coefficient inference because columns are dependent. |
| No automatic scaling of indicators | Every indicator is already 0/1; standardising them would increase the influence of rare categories. Alternative scaling can be considered inside training-only validation. |
| No oversampling or synthetic records now | Imbalance is modest; evaluate errors and any class-weight option inside validation before changing the distribution. |
| No engineered features or feature selection | No extra measurements can be recovered from the codes. Descriptive rankings alone do not establish incremental predictive value. |
| Shared groups and pipelines | Group all identical full-feature vectors together and fit the pipeline inside each training fold. |

`src/preprocessing.py` provides a validated loader and **unfitted** encoder/pipeline factories for full and single-attribute classifiers. The categories come from the original ARFF schema; no label information selects them. Invalid codes raise an error instead of being silently ignored.

## PCA handoff and evaluation boundary

Rushan should use the original 30 predictor columns as the starting point for the course's PCA dimension exercise and explicitly justify standardisation and the ordinal-code approximation. A one-hot PCA would address a different, 68-column representation with algebraic dependencies and must not silently replace the 30-attribute analysis. Final PCA conventions must follow the lectures. Any PCA used as predictive preprocessing belongs inside training folds.

This EDA inspected the **full dataset, including labels**. A later split from this same dataset must not be described as a completely untouched holdout. To limit adaptive selection, retain all attributes and agree/freeze the model candidates, metrics and evaluation protocol before experiments; disclose the full-data EDA. Nested group-aware validation can isolate algorithmic tuning but does not erase prior analyst exposure. A truly untouched assessment would require separate data.

## Reproduction and quality checks

```sh
python scripts/verify_stage1.py
python scripts/eda.py
python scripts/verify_stage2.py
```

Verification independently reconciles frequencies and TV, checks raw hashes, tests the metadata/target guards, and verifies that training-only encoders transform disjoint groups consistently into 68 binary columns. The synthetic split used by that test is **not** a proposed evaluation split. All four figures were visually reviewed. No fitted model or model-performance claim is produced in Stage 2.
