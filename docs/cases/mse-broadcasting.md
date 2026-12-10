# MSE broadcasting

## Question and prerequisites

Does mean squared error (MSE) compare each target with the prediction for the same record? MSE is the average of the squared differences between targets and predictions. You need basic NumPy array shapes to follow this example.

## Original synthetic input

The targets are `[1, 2, 3]`, shape `(3,)`. The predictions are `[[0], [1], [2]]`, shape `(3, 1)`. No model is trained and no dataset is needed.

## Misleading operation and correction

NumPy broadcasts shapes `(3,)` and `(3, 1)` to `(3, 3)`, so `target - prediction` compares every target with every prediction: nine pairs instead of three. The mean of those squares is `21/9 = 2.3333`. No error or warning appears.

The correction requires `target.shape == prediction.shape` and raises `ValueError` otherwise. After the predictions are flattened to shape `(3,)`, the three corresponding pairs give `(1 + 1 + 1)/3 = 1.0`.

## Run and verification

```text
python -m ml_failure_lab run mse-broadcasting
python -m ml_failure_lab verify mse-broadcasting --approach bad
python -m ml_failure_lab verify mse-broadcasting --approach fixed
```

Measured output is `2.3333` for `bad` and `1.0` for `fixed`. The bad verification exits 1. The fixed verification exits 0: it checks that aligned arrays give `1.0` and that the `(3,)` / `(3, 1)` pair raises `ValueError`.

## Output

Exact output of `python -m ml_failure_lab run mse-broadcasting`:

```text
Does MSE compare corresponding target and prediction elements?

approach=bad | mse=2.3333333333333335
approach=fixed | mse=1.0

Requirement: MSE must reject target and prediction arrays whose shapes do not match.
NumPy broadcasts shapes (3,) and (3, 1) into (3, 3), producing an incorrect MSE of 2.3333 instead of 1.0. Matching shapes before subtraction prevents this.

Limit: This small example demonstrates shape-related broadcasting errors, not every possible source of incorrect MSE.
```

## Limits and reference

The shape check detects this error; it does not prove the predictions are in the same order as the targets. Flattening with `reshape(-1)` is only valid when that order is known. Other MSE mistakes, such as wrong units, are outside this case.

Reference: [NumPy broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html).

Intentional broadcasting answers a real question: building a pairwise matrix of differences
between two short vectors is exactly what `a[:, None] - b[None, :]` is for. The mistake is
calling the resulting matrix an error score.
