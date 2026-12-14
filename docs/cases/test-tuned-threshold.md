# A threshold tuned on the final test labels

## Question and prerequisites

Was the decision threshold chosen without the final test labels? A threshold
turns a probability into a label, and picking it is a decision like any other:
if the final test rows take part in that decision, the test no longer measures
performance on unseen data. You need basic NumPy arrays to follow this example.

## Original synthetic input

Two disjoint sets of four records, with scores and labels fixed in the case
module. The IDs are `v1`–`v4` for validation and `t1`–`t4` for the final test.
The validation scores separate its two labels cleanly at the middle candidate;
the test scores need the highest candidate of the grid to separate theirs. The
grid holds three candidates, and `0.5` and `0.7` are the two that matter here.
No model is trained and no dataset is downloaded; the scores stand in for a
fitted model's output.

## Misleading operation and correction

The misleading workflow sweeps the grid on the final test labels. Threshold
`0.7` scores `1.00` there, and `0.5` also scores `0.75`; the run reports `1.00`
as the test result, though the test rows chose that threshold.

The correction tunes on the validation rows only, freezes the winner (`0.5`),
and then evaluates the final test once: `0.75`. Selection records the IDs it was
given and raises if any final-test ID appears, so the test set cannot leak into
the choice by accident. A validation pick and a test pick can agree; the order
is what matters, and the record of the selection input is what proves it.

## Selection rule

- **Metric:** accuracy, the share of rows whose predicted label matches the label.
- **Comparison:** a score at or above the threshold is predicted `1`, so the rule is `>=`, and the grid runs over its candidates in ascending order.
- **Tie-breaking:** the first threshold in that order wins, so a tie never depends on which candidate happened to be visited first.

The two candidates that matter, tuned on the four validation rows with labels `0, 0, 1, 1`:

| threshold | predicted | accuracy |
| --- | --- | --- |
| 0.5 | 0, 0, 1, 1 | 1.00 |
| 0.7 | 0, 0, 0, 1 | 0.75 |

`0.5` wins with `1.00`. Frozen there on the test rows, with labels `0, 0, 1, 1`, it predicts `0, 1, 1, 1` and scores `0.75`. The test sweep alone would pick `0.7`, which predicts `0, 0, 1, 1` and scores `1.00` on rows that chose it. The lowest candidate agrees with the winner on the validation rows, so the tie-break keeps both, and the order is what decides.

The selection records the IDs it saw, and `select_on_validation` compares those with the final-test IDs instead of a second copy of its own arguments.

## Run and verification

```text
python -m ml_failure_lab run test-tuned-threshold
python -m ml_failure_lab verify test-tuned-threshold --approach bad
python -m ml_failure_lab verify test-tuned-threshold --approach fixed
```

The bad verification exits 1. The fixed verification exits 0: it checks that
validation selects `0.5`, that the frozen test scores `0.75`, and that a
selection call given a final-test ID raises.

## Output

Exact output of `python -m ml_failure_lab run test-tuned-threshold`:

```text
Was the decision threshold chosen without the final test labels?

approach=bad | threshold=0.7 | test_accuracy=1.0
approach=fixed | threshold=0.5 | test_accuracy=0.75

Requirement: Threshold selection must see only validation records, and no final-test record may reach it.
Tuning on the test rows finds threshold 0.7, which scores 1.00 there because it was chosen on those same four rows. Tuning on validation picks 0.5, and frozen at that value it scores 0.75 on the test. The 1.00 was never a test score: the test answered the question the tuning asked.

Limit: This shows the effect of one threshold sweep on a small synthetic fixture. It does not cover a grid chosen after seeing test results, several thresholds compared across teams, or a metric other than accuracy, such as recall at a fixed precision.
```

## Limits and reference

Four rows per set make the arithmetic checkable, not realistic: a real sweep has
more thresholds and a noisier validation set, and the validation winner can be
worse on the test than a test-tuned one. That gap is the point, not a defect.
Choosing a metric threshold for a business cost, or reporting recall at a fixed
precision, needs its own case.

Reference: [scikit-learn `TunedThresholdClassifierCV`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html),
which tunes on a separate validation split and then scores the untouched test
set, and the [common pitfalls guide](https://scikit-learn.org/stable/common_pitfalls.html)
on data leakage during model selection.
