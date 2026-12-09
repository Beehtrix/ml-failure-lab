# Comparing models on different held-out records

## Question and prerequisites

Does a paired comparison of two candidate models measure their error on **the same held-out records**?

A **target** is the actual value for a record, a **prediction** is a candidate's estimate, and a **record ID** identifies which example was evaluated. The mean squared error (MSE) averages `(target - prediction) ** 2` over the evaluated records, so lower is better on the same test set. This case needs only arithmetic and record IDs; it does not train any models.

## Synthetic fixture

All four original held-out records have target zero. The values below are stored predictions, not results claimed from training.

| Record ID | Target | Candidate A prediction | Candidate B prediction |
|---|---:|---:|---:|
| 101 | 0 | 0 | 1 |
| 102 | 0 | 0 | 1 |
| 103 | 0 | 0 | 1 |
| 104 | 0 | 3 | 1 |

## Misleading comparison

Evaluate A on only record IDs 101, 102 and 103, but evaluate B on IDs 101, 102, 103 and 104. A's measured MSE is `(0 + 0 + 0) / 3 = 0`; B's is `(1 + 1 + 1 + 1) / 4 = 1`. A appears better, but the result **does not support a paired comparison**. A never faced the difficult fourth record.

The executable case keeps each candidate's actual evaluated record IDs, targets and predictions alongside its measured score. The check rejects the mismatched ID sets. Equal sample counts are **not enough**: two equally long results with different record IDs also fail.

## Correction

Evaluate **both** candidates on all four records. A now has MSE `(0 + 0 + 0 + 9) / 4 = 2.25`; B still has MSE `1`. On this shared evaluation set, B has lower error.

Predictions are looked up by **record ID**, not aligned by list position. The comparison also checks that the target for a given ID agrees between results. Therefore, two results with the same IDs in different orders are comparable and cannot silently pair a prediction with the wrong target. Tests use a separate fixture with distinct target values to verify this ordering behavior.

## Run and verify

```text
python -m ml_failure_lab run different-comparison-records
python -m ml_failure_lab run different-comparison-records --json
python -m ml_failure_lab verify different-comparison-records --approach bad
python -m ml_failure_lab verify different-comparison-records --approach fixed
```

The incorrect check prints `FAIL` and exits with code 1. The corrected check prints `PASS` and exits with code 0. The run prints both comparisons and their actual measurements. Tests check the manually calculated MSE values and the evaluated IDs, rather than merely checking the approach label.

## Output

Exact output of `python -m ml_failure_lab run different-comparison-records`:

```text
Were candidates A and B scored on the same held-out records?

approach=bad | candidate_a={'candidate': 'A', 'evaluated_records': ({'record_id': 101, 'target': 0.0, 'prediction': 0.0}, {'record_id': 102, 'target': 0.0, 'prediction': 0.0}, {'record_id': 103, 'target': 0.0, 'prediction': 0.0}), 'mse': 0.0} | candidate_b={'candidate': 'B', 'evaluated_records': ({'record_id': 101, 'target': 0.0, 'prediction': 1.0}, {'record_id': 102, 'target': 0.0, 'prediction': 1.0}, {'record_id': 103, 'target': 0.0, 'prediction': 1.0}, {'record_id': 104, 'target': 0.0, 'prediction': 1.0}), 'mse': 1.0} | paired_comparison_valid=False | apparent_winner=A
approach=fixed | candidate_a={'candidate': 'A', 'evaluated_records': ({'record_id': 101, 'target': 0.0, 'prediction': 0.0}, {'record_id': 102, 'target': 0.0, 'prediction': 0.0}, {'record_id': 103, 'target': 0.0, 'prediction': 0.0}, {'record_id': 104, 'target': 0.0, 'prediction': 3.0}), 'mse': 2.25} | candidate_b={'candidate': 'B', 'evaluated_records': ({'record_id': 101, 'target': 0.0, 'prediction': 1.0}, {'record_id': 102, 'target': 0.0, 'prediction': 1.0}, {'record_id': 103, 'target': 0.0, 'prediction': 1.0}, {'record_id': 104, 'target': 0.0, 'prediction': 1.0}), 'mse': 1.0} | paired_comparison_valid=True | apparent_winner=B

Requirement: A paired comparison must use the same evaluated record IDs and the same target for each ID, regardless of record order.
Comparing A on only three easy records (MSE 0) against B on four (MSE 1) misleadingly favors A. On all four records, A's MSE is 2.25 and B's is 1; B performs better for this declared paired benchmark.

Limit: These are synthetic stored predictions, not trained models. Separate independent test sets can be valid for other study designs; this check applies to a paired comparison on the same held-out records.
```

## Limits and references

This is a deliberately tiny paired benchmark with synthetic stored predictions and four records. It illustrates **comparison-set alignment**, not which model will generalize to other data. Studies using separate independent samples may be valid for other questions and statistical designs; those are not paired comparisons of predictions on identical held-out records.

See [scikit-learn's cross-validation guide](https://scikit-learn.org/stable/modules/cross_validation.html) and [model evaluation guide](https://scikit-learn.org/stable/modules/model_evaluation.html) for broader evaluation practices.
