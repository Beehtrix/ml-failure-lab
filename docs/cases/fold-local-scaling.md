# Fold local scaling

The original records are `[0, 2, 4, 100, 102, 104]`. KFold holds
out two adjacent rows in each of three folds. The misleading workflow
learns a mean of 52 on all six values before transforming each validation
pair. The corrected workflow fits a fresh scaler on the four training
rows of each fold.

| Validation rows | Global mean | Training-only mean |
| --- | ---: | ---: |
| 0, 2 | 52 | 77.5 |
| 4, 100 | 52 | 52 |
| 102, 104 | 52 | 26.5 |

The middle fold has the same mean in both cases. That coincidence is why
verification checks which IDs went into the scaler on every fold, in
addition to comparing the actual training mean. Real pipelines can put
the scaler inside an sklearn Pipeline and pass the pipeline to
cross-validation.

```text
python -m ml_failure_lab run fold-local-scaling
python -m ml_failure_lab verify fold-local-scaling --approach bad
python -m ml_failure_lab verify fold-local-scaling --approach fixed
```
