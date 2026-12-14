# Metrics after restoring the target units

## Question and prerequisites

Is a reported error in the units the target was declared in? A model that was
trained on a transformed target predicts on that scale, and an error computed
against the original target without undoing the transform has no meaning. You
need basic NumPy arrays to follow this example.

## Original synthetic input

Three synthetic targets in metres: `[100, 200, 300]`. The model was trained on
the scaled target `z = (y - 200) / 100`, which is `[-1, 0, 1]` here, and it
predicts `[-0.9, 0.1, 1.1]`. The affine transform keeps every number exact, so
each step can be checked by hand. No model is trained and no dataset is needed.

## Misleading operation and correction

The misleading report takes the mean of the squared differences between the
metre targets and the scaled predictions, as if both were metres:
`(100 - -0.9)^2`, `(200 - 0.1)^2`, `(300 - 1.1)^2`. That is
`139482.03 / 3 = 46494.01`, printed with no unit, which reads as a large error
in metres.

The correction inverts the transform first (`y = 100 * z + 200`), so the
prediction is back in metres: `110`, `210` and `310`. Every record then misses
by `10 m`, so the error is `100 m^2` and the RMSE is `10 m`. The name of each
number carries the unit: MSE in square metres, RMSE in metres.

An MSE on the scaled target is a valid, separate number: `0.01` scaled units,
which is `100 / 100^2`. It can compare runs of the same model on the same
scaling. It is not a report of error in metres, and it must be labelled as the
scaled metric when it is shown.

## Run and verification

```text
python -m ml_failure_lab run restored-units
python -m ml_failure_lab verify restored-units --approach bad
python -m ml_failure_lab verify restored-units --approach fixed
```

The bad verification exits 1. The fixed verification exits 0: it checks the
`100` MSE in square metres, the `10` RMSE in metres, and that the inverse
transform returns `[110, 210, 310]` metres.

## Output

Exact output of `python -m ml_failure_lab run restored-units`:

```text
Is the reported error in the units the target was declared in?

approach=bad | mse=46494.01 | predicted_scaled=[-0.9, 0.1, 1.1]
approach=fixed | mse_m2=100.0 | rmse_m=10.0 | restored_m=[110.0, 210.0, 310.0]
approach=fixed | mse_scaled=0.010000000000000004

Requirement: An error against a target in metres must be reported in square metres and metres, after the prediction is restored to metres.
The model was trained on the scaled target z = (y - 200) / 100, so its prediction of -0.9, 0.1 and 1.1 is on that scale. Comparing it with the metre targets gives an MSE of 46494.01 with no unit, which reads as a real error in metres. Restoring the predictions with y = 100 * z + 200 first gives 110, 210 and 310 m; every record misses by 10 m, so the MSE is 100 m^2 and the RMSE is 10 m. An MSE on the scaled target is a valid separate number (0.01 scaled units, which is 100 / 100^2) only when it is labelled as scaled units and compared across runs, never reported as an error in metres.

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
