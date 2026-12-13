# Our work on phishing website detection

## The question

How well can we detect phishing using the recorded characteristics of a website? We used the UCI Phishing Websites dataset. It has **11,055 records** and **30 predictors**, or clues that a classifier can use. Examples include categories based on a website's HTTPS certificate and the destinations of its links. Each record also has a label that says whether it was phishing or legitimate.

## Stage 3 · How much do the clues overlap?

Principal component analysis (PCA) combines the original predictor columns into new columns called *components*. It orders those components by how much variation they capture. A component can summarize a pattern that several original clues share.

We standardized the 30 columns and ran PCA on the full dataset. This step describes the predictors, so the phishing labels played no role and a train/test split was unnecessary. The three rules from Lecture 4-3, slide 36, gave these estimates.

| Rule | Components retained | Variation captured |
|---|---:|---:|
| Broken stick | 3 | 40.17% |
| Kaiser | 9 | 65.16% |
| Condition number (10) | 18 | 88.86% |

Each rule sets a different cutoff for how much variation a component should explain. Giving each of the 5,785 distinct rows of predictors equal weight produced the same counts. In 300 resamples of the predictor groups, broken stick and Kaiser gave the same count every time. The condition-number rule returned 18 components 290 times and 17 components 10 times.

See [the Stage 3 methods, plot and reproduction instructions](docs/stage_3_pca.md). The script is [scripts/pca.py](scripts/pca.py).

## Stage 4 · How useful is each clue on its own?

We trained **30 separate logistic regressions**, one per original predictor. A logistic regression here learns how risky each category of a particular clue tends to be. We used one-hot encoding, which gives each category its own yes/no input. The baseline gives every test record the same score, equal to the phishing rate in the training data.

All models used Brian's five saved outer splits, with identical sets of 30 predictor values kept together. For each outer split, we used five smaller splits within its training data to choose the regularization setting, which controls how strongly the model can react to its inputs. We then retrained on the outer training rows and scored the held-out rows. Each record was scored once per model. The Stage 3 component counts summarize the data, while these classifiers use the original predictors individually.

**ROC AUC** measures how well a model ranks phishing above legitimate records across score cutoffs. A constant score gives 0.5, and perfect ranking gives 1.0. At a cutoff of 0.5, *recall* is the share of phishing records the model flags. The *false-positive rate* is the share of legitimate records it flags.

| Model | Mean ROC AUC | Phishing recall | False-positive rate |
|---|---:|---:|---:|
| `SSLfinal_State` | 0.894 | 85.7% | 8.6% |
| `URL_of_Anchor` | 0.876 | 66.3% | 0.6% |
| Training prevalence baseline | 0.500 | 0.0% | 0.0% |

`SSLfinal_State` ranked first in each outer split. At cutoff 0.5 it missed **701** phishing records and raised **527** false alarms. `URL_of_Anchor` missed **1,652** and raised **36** false alarms. These are provisional results on the historical benchmark under the shared validation proposal.

See [the Stage 4 methods, plot and full results](docs/stage_4_single_attribute.md). Run `python scripts/single_attribute.py` with the repository's pinned dependencies to reproduce the full ranking, tuning choices and held-out predictions in `results/single_attribute/`.

[UCI dataset](https://doi.org/10.24432/C51W2X) · [Shared evaluation protocol](docs/validation_protocol.md)
