# Validation target encoding

Target encoding substitutes a numeric value for a category. This example
uses that category's mean target. The training rows have labels `[0, 0]`
for category a and `[1, 0]` for category b. The validation inputs are a,
a, and a new category, with labels `[1, 1, 1]` kept for later scoring.

The misleading fit includes the validation labels, raising the value
for a from 0 to 0.5 and creating a mapping for the new category using
its own label. Its encoded values are `[0.5, 0.5, 1.0]`.

The corrected fit uses training rows only. It reuses the learned mean
of 0 for both a inputs and the overall training mean of 0.25 for the
unknown category. The resulting `[0, 0, 0.25]` is unchanged when the
validation labels are replaced with zeros.

A training-row target encoder may also need out-of-fold estimates or
smoothing to avoid overfit. This case covers the holdout boundary.

```text
python -m ml_failure_lab run validation-target-encoding
python -m ml_failure_lab verify validation-target-encoding --approach bad
python -m ml_failure_lab verify validation-target-encoding --approach fixed
```

## Output

Exact output of `python -m ml_failure_lab run validation-target-encoding`:

```text
Could changing a validation label influence the validation encodings?

approach=bad | fit_ids=[0, 1, 2, 3, 4, 5, 6] | validation_ids=[4, 5, 6] | means={'a': 0.5, 'b': 0.5, 'new': 1.0} | fallback=0.5714285714285714 | validation_values=[0.5, 0.5, 1.0]
approach=fixed | fit_ids=[0, 1, 2, 3] | validation_ids=[4, 5, 6] | means={'a': 0.0, 'b': 0.5} | fallback=0.25 | validation_values=[0.0, 0.0, 0.25]

Requirement: Fit the category means and fallback using only the training labels.
Category a moves from 0 to 0.5 when validation labels enter the fit.

Limit: This holdout example does not address out-of-fold training encodings.
```
