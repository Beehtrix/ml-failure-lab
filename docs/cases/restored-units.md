# Metrics after restoring the target units

## Question and prerequisites

Is a reported error in the units the target was declared in? A model that was
trained on a transformed target predicts on that scale, and an error computed
against the original target without undoing the transform has no meaning. You
need basic NumPy arrays to follow this example.

## Original synthetic input

Three synthetic targets in metres: `[100, 200, 300]`. A model was trained on
`log1p` metres, so it predicts `4.6772`, `5.2017` and `5.5841`, which is
`log1p` of `106.6667`, `206.6667` and `306.6667` metres. Each prediction misses
its record by exactly 6.6667 m. No model is trained and no dataset is needed.

## Misleading operation and correction

The misleading report takes the mean of the squared differences between the
metre targets and the log-scale predictions, as if both were metres:
`(100 - 4.6772)^2`, `(200 - 5.2017)^2`, `(300 - 5.5841)^2`. The mean is
`44525.2`, printed with no unit, which reads as a large error in metres.

The correction inverts the transform first (`expm1`), so the prediction is back
in metres, and only then reports the error. That gives `44.4449 m^2` and an RMSE
of `6.6667 m`, which is the miss per record. The name of each number carries the
unit: MSE in square metres, RMSE in metres.

An MSE on the transformed scale can be a valid, separate number, for comparing
runs of the same model on the same transform. It is not a report of error in the
target's units, and it must be labelled as the transformed metric when it is
shown.

## Run and verification

```text
python -m ml_failure_lab run restored-units
python -m ml_failure_lab verify restored-units --approach bad
python -m ml_failure_lab verify restored-units --approach fixed
```

The bad verification exits 1. The fixed verification exits 0: it checks the
`44.4449` MSE in square metres, the `6.6667` RMSE in metres, and that `expm1`
returns the predictions to metres.

## Output

Exact output of `python -m ml_failure_lab run restored-units`:

```text
Is the reported error in the units the target was declared in?

approach=bad | mse=44525.19839772685
approach=fixed | mse_m2=44.44488888999938 | rmse_m=6.666699999999953

Requirement: An error against a target in metres must be reported in square metres and metres, after the prediction is restored to metres.
The model was trained on log1p metres, so its prediction of 4.6772, 5.2017 and 5.5841 is on that scale. Comparing it with the metre targets gives an MSE of about 44525.2 with no unit, which reads as a real error in metres. Restoring the predictions first gives an MSE of 44.4 m^2 and an RMSE of 6.7 m, which is the 6.6667 m miss per record. An MSE on the transformed scale is a valid separate number only when it is labelled as such and compared across runs, never reported as an error in the target's units.

Limit: This shows the effect of one wrong-unit report on a small synthetic fixture. It does not cover a non-invertible transform, a skewed target where RMSE hides the shape, or a model that predicts a standardised target.
```

## Limits and reference

An RMSE in metres is readable, but it hides the shape of the error: two models
with the same RMSE can fail on different records. A transform that cannot be
inverted, or one applied to the features instead of the target, is outside this
case.

Reference: [scikit-learn `TransformedTargetRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html),
which applies `inverse_transform` before it scores the prediction, and
[`mean_squared_error`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_error.html).
