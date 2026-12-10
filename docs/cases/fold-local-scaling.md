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

## Output

Exact output of `python -m ml_failure_lab run fold-local-scaling`:

```text
Were scaling parameters fitted without the fold's validation rows?

approach=bad | folds=[{'fit_ids': [0, 1, 2, 3, 4, 5], 'validation_ids': [0, 1], 'training_mean': 77.5, 'fitted_mean': 52.0, 'validation_transformed': [-1.0394457766726048, -0.9994670929544278]}, {'fit_ids': [0, 1, 2, 3, 4, 5], 'validation_ids': [2, 3], 'training_mean': 52.0, 'fitted_mean': 52.0, 'validation_transformed': [-0.9594884092362507, 0.9594884092362507]}, {'fit_ids': [0, 1, 2, 3, 4, 5], 'validation_ids': [4, 5], 'training_mean': 26.5, 'fitted_mean': 52.0, 'validation_transformed': [0.9994670929544278, 1.0394457766726048]}]
approach=fixed | folds=[{'fit_ids': [2, 3, 4, 5], 'validation_ids': [0, 1], 'training_mean': 77.5, 'fitted_mean': 77.5, 'validation_transformed': [-1.8252987247988919, -1.7781942415782754]}, {'fit_ids': [0, 1, 4, 5], 'validation_ids': [2, 3], 'training_mean': 52.0, 'fitted_mean': 52.0, 'validation_transformed': [-0.9409955968533877, 0.9409955968533877]}, {'fit_ids': [0, 1, 2, 3], 'validation_ids': [4, 5], 'training_mean': 26.5, 'fitted_mean': 26.5, 'validation_transformed': [1.7781942415782754, 1.8252987247988919]}]

Requirement: Every scaler sees only the corresponding fold's training rows.
A global mean of 52 conceals fold-specific shifts in the inputs.

Limit: With a different estimator or split, the score effect may differ.
```

## Limits and reference

One scaler fitted on every value answers a different question correctly: describing the
columns of a single fixed table, or preparing inputs for a final fit after evaluation has
finished. It is wrong only when the score must stand for a procedure that never saw the
held-out rows.

See [scikit-learn's common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage-during-pre-processing).
