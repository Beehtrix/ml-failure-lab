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
