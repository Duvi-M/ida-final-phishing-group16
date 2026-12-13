# Exploratory comparison at low false-positive rates

We compared the two leading single predictors, `SSLfinal_State` and
`URL_of_Anchor`, with a rule that uses both. We chose the pair after reviewing
the single-attribute results, so this is a follow-up to the Stage 4 comparison.

For each of the five saved outer folds, we enumerated sets of category patterns
on the training rows. For each false-positive target (0.5%, 1%, or 2%), we
selected the set of patterns with the most detected phishing records while
keeping training false positives within the target. Ties favored fewer false
positives. We applied the selected patterns to the held-out rows. This used the
same audited data and grouped outer folds as the single-attribute experiment.

| Rule at the 1% training target | Phishing detected | Phishing recall | False alarms | False-positive rate |
|---|---:|---:|---:|---:|
| Certificate clue only | 1,146 | 23.4% | 21 | 0.34% |
| Link clue only | 3,246 | 66.3% | 36 | 0.58% |
| Both clues | 3,398 | 69.4% | 57 | 0.93% |

The two-clue rule detected 152 more phishing records than the link-only rule
and raised 21 additional false alarms. Its pooled false-positive rate was
below 1%, while three of the five held-out folds exceeded 1%. A target applied
on training rows does not guarantee the same rate on new records.

At the tighter 0.5% training target, the two-clue rule caught 65.2% of phishing
records at a pooled false-positive rate of 0.34%. At that target the
certificate-only rule caught 23.4%, and the link-only rule raised no flags.

## Reproduce

With the pinned requirements installed, run `python scripts/low_fpr_rules.py`
from the repository root. The [per-fold results](../results/low_fpr_rules/per_fold.csv)
record the selected patterns as lists of codes, in certificate-then-link order
for the two-clue rule. The [summary](../results/low_fpr_rules/summary.csv) pools
the held-out counts and reports recall and false-positive rates at all three targets.
