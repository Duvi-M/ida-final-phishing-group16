# Two attributes lead the single-predictor comparison

30 one-hot logistic regressions · five grouped outer folds

![Top attributes by ROC AUC and their recall and false-positive rates](../report/images/single_attribute/top_attributes.png)

| Leading attribute | ROC AUC | Missed phishing | False alarms |
|---|---:|---:|---:|
| `SSLfinal_State` | 0.894 | 701 | 527 |
| `URL_of_Anchor` | 0.876 | 1,652 | 36 |

Error counts at threshold 0.5, pooled across all outer folds.

<!--
Speaker notes (~60 seconds)
- Each model saw one original attribute. It was tuned on the saved inner folds and evaluated on the same held-out groups as every other model.
- The dashed line is the constant-score baseline at ROC AUC 0.5. SSLfinal_State led in every outer fold.
- At the same 0.5 probability threshold, URL_of_Anchor gave fewer false alarms and missed more phishing records. This is the single-predictor comparison for the full models.
- The shared validation protocol is under team review.

Sources
- UCI Phishing Websites audited data.
- results/single_attribute/comparison.csv and docs/validation_protocol.md.
-->
