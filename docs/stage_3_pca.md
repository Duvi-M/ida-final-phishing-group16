# Stage 3 — Linear dimension by PCA

Rushan Khamatyarov · Group 16

## Data and method

We analysed all 11,055 audited records using the 30 original binary and ternary predictor columns in their published coding. The shared loader excludes `Result`, `is_phishing`, `row_id`, and `feature_group`. Repeated vectors retain their original frequency.

The primary analysis uses correlation PCA. Centering and scaling each column to unit variance gives the attributes equal initial weight. This avoids assigning greater weight to predictors simply because their source codes have larger empirical variances. We repeated the calculation on the covariance of the centered, unscaled codes to check the effect of this choice.

Let $\lambda_1 \ge \dots \ge \lambda_m$ be the sorted eigenvalues, with $m=30$, and let $p_i=\lambda_i/\sum_j\lambda_j$ be the share of total variance explained by component $i$. We used the three rules from Lecture 4-3, slide 36. [Skoltech lecture materials](https://lms.skoltech.ru/courses/6406/files/folder/Slides%20for%20lectures)

| Rule | Retention criterion |
|---|---|
| Kaiser | Keep each component with $p_i>1/m$. |
| Broken stick | Let $b_i=(1/m)\sum_{j=i}^m 1/j$ be the expected share of the $i$th largest piece of a randomly broken unit stick. Keep the leading components up to, but excluding, the first $i$ with $p_i<b_i$. |
| Condition number (10) | Keep each component with $p_i\ge p_1/10$. |

## Results

| Rule | PCs retained with standardization | Variance retained | PCs retained with centering only | Variance retained |
|---|---:|---:|---:|---:|
| Kaiser | 9 | 65.16% | 9 | 68.80% |
| Broken stick | 3 | 40.17% | 3 | 38.35% |
| Condition number (10) | 18 | 88.86% | 18 | 91.04% |

![Standardized PCA scree plot and cumulative variance at 3, 9 and 18 PCs](../report/images/pca/dimension_estimates.png)

The standardized spectrum first falls below the broken-stick expectation at PC 4 (5.27% observed versus 7.21% expected). Some later PCs exceed their own expected shares, so counting all such crossings would give a different rule. The Kaiser threshold is 3.33% of total variance, between PC 9 (3.51%) and PC 10 (3.14%). The condition-number threshold is 1.79%, between PC 18 (1.91%) and PC 19 (1.46%).

The three estimates differ because the rules compare the spectrum against different baselines. Centering alone gives the same component counts on these data and changes the amount of variance each count retains. The analysis treats the category codes as numerical distances, including equal spacing in ternary codes. The estimates describe linear variance in that representation, and whether reducing to any of these dimensions preserves phishing detection performance is a separate predictive question.

## Robustness to repeated predictor vectors

The primary result weights every original record equally. To check how much repetition matters, we reran PCA with one observation per distinct predictor vector. All three rules retained the same number of components on the 5,785 distinct vectors.

| Rule | PCs retained | Variance retained, standardized | Variance retained, centered only |
|---|---:|---:|---:|
| Kaiser | 9 | 63.80% | 67.76% |
| Broken stick | 3 | 38.84% | 37.91% |
| Condition number (10) | 18 | 87.96% | 90.03% |

We also drew 5,785 groups with replacement in each of 300 bootstrap resamples (seed 20261213). Each draw of a group included every record in that group. We recomputed standardization and PCA for each resample.

| Rule | Bootstrap component counts |
|---|---|
| Kaiser | 9 in 300/300 resamples (100%) |
| Broken stick | 3 in 300/300 resamples (100%) |
| Condition number (10) | 18 in 290/300 resamples (96.7%), 17 in 10/300 (3.3%) |

The condition-number cutoff sometimes crosses PC 18 under resampling. These frequencies describe stability under resampling the observed groups of identical predictor vectors. The dataset lacks domain and time identifiers for assessing stability across websites or collection periods.

## Reproduce

From the repository root, install `requirements.txt` and run:

```sh
python scripts/pca.py
```

The script generates [dimension estimates](../results/pca/dimensions.csv), the [full spectra and thresholds](../results/pca/spectrum.csv), [bootstrap counts](../results/pca/bootstrap_dimensions.csv), [data and runtime provenance](../results/pca/provenance.json), and the report figure. The output shares are fractions. The [LaTeX section](../report/sections/pca.tex) is included in `report/main.tex`, and the [slide material](../slides/pca.md) uses the same figure.
