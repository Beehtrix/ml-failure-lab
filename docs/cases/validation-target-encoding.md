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
