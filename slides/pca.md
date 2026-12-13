# PCA estimates range from 3 to 18 components

11,055 records · 30 original predictor codes · standardized PCA

![Variance by component and cumulative variance at the retained dimensions](../report/images/pca/dimension_estimates.png)

| Rule | Components | Variance retained |
|---|---:|---:|
| Broken stick | 3 | 40.2% |
| Kaiser | 9 | 65.2% |
| Condition number (10) | 18 | 88.9% |

<!--
Speaker notes (~60 seconds)
- We centered and standardized each original attribute so each started with the same variance. PCA did not use the labels.
- Point to the first broken-stick crossing at PC 4. Kaiser compares each share with the mean, 1/30. The condition-number cutoff is one tenth of the leading share.
- Centering alone and giving each distinct vector equal weight both recover the same counts. In 300 group bootstrap resamples, only the condition-number count varied, between 17 and 18. The analysis uses the published category codes as numeric inputs.
- Transition to the classifier experiments. Variance retained measures the predictor representation, while the next stage measures phishing discrimination.

Sources
- Mirkes, Data Mining, Lecture 4-3 (2026), slide 36.
- UCI Phishing Websites, audited data, results/pca/dimensions.csv, and results/pca/bootstrap_dimensions.csv.
-->
