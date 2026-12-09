# Resampled test population

The held-out set has 90 actual negatives and ten actual positives.
Stored predictions get 72 negatives and six positives right. The bad
workflow repeats each positive row nine times and reports the result as
if each test record had contributed once. Each individual prediction
stays the same.

| Scoring population | TN | FP | FN | TP | Accuracy | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 72 | 18 | 4 | 6 | 78/100 | 6/24 | 6/10 |
| Equal class weights | 72 | 18 | 36 | 54 | 126/180 | 54/72 | 54/90 |

Accuracy changes because the more difficult class gets more weight.
Precision changes because it compares true and false positives from
different target classes. Recall stays 0.6 because both components use
the same positive weights. Verification compares the actual ID counts.
An explicitly labelled balanced report can be valid as a separate view.

```text
python -m ml_failure_lab run resampled-test-population
python -m ml_failure_lab verify resampled-test-population --approach bad
python -m ml_failure_lab verify resampled-test-population --approach fixed
```

## Output

Exact output of `python -m ml_failure_lab run resampled-test-population`:

```text
Did an original-population report score every test ID exactly once?

approach=bad | purpose=original_population_report | scored_ids=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99] | positive_record_weight=1 | confusion={'tn': 72, 'fp': 18, 'fn': 36, 'tp': 54} | accuracy=0.7 | precision=0.75 | recall=0.6
approach=fixed | purpose=original_population_report | scored_ids=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99] | positive_record_weight=1 | confusion={'tn': 72, 'fp': 18, 'fn': 4, 'tp': 6} | accuracy=0.78 | precision=0.25 | recall=0.6

Requirement: Use all of the original IDs once for an unweighted population report.
Repeating positives lowers accuracy and raises precision.

Limit: A labelled class-balanced report can answer a different question.
```
