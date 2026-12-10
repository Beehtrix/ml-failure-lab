# Test scaler refit

## Question and prerequisites

Did test preprocessing preserve the scale and origin learned on the training set? Feature transformers such as `StandardScaler` compute summary statistics (sample mean $\mu$ and standard deviation $\sigma$) during fitting. When test observations are scaled by independently fitting a new transformer rather than applying the training-fitted one, the coordinate system shifts. You need basic familiarity with feature scaling ($z = (x - \mu) / \sigma$) to follow this example.

## Original synthetic input

The training fixture defines a single continuous feature with two observations:

$$X_{\text{train}} = [[0.0], [2.0]]$$

Fitting a `StandardScaler` on this training set computes:

$$\mu_{\text{train}} = 1.0, \quad \sigma_{\text{train}} = 1.0$$

The primary test set introduces higher-magnitude observations:

$$X_{\text{test}} = [[10.0], [12.0]]$$

In the model's training coordinate system, these test observations correspond to $z = (10.0 - 1.0) / 1.0 = 9.0$ and $z = (12.0 - 1.0) / 1.0 = 11.0$. A second shifted test fixture evaluates $X_{\text{shift}} = [[4.0], [6.0]]$, corresponding to $z = [[3.0], [5.0]]$.

## Misleading operation and correction

In the incorrect workflow, a new `StandardScaler` is fitted directly on the test data:

$$\text{test\_scaler} = \text{StandardScaler}().\text{fit}(X_{\text{test}})$$

This computes test statistics $\mu_{\text{test}} = 11.0$ and $\sigma_{\text{test}} = 1.0$, transforming $[[10.0], [12.0]]$ into:

$$[[-1.0], [1.0]]$$

Even though the transformed array has valid dimensions and numeric types, its coordinates are shifted relative to the training feature space. A model or threshold rule trained to recognize $z > 5.0$ as a high-value signal fails silently, outputting $[0, 0]$ instead of $[1, 1]$.

The correction reuses the pre-fitted transformer from training:

$$X_{\text{test, scaled}} = \text{training\_scaler}.\text{transform}(X_{\text{test}})$$

This transforms $[[10.0], [12.0]]$ into $[[9.0], [11.0]]$, strictly preserving the training coordinate system and producing the correct predictions $[1, 1]$.

## Run and verification

```text
python -m ml_failure_lab run test-scaler-refit
python -m ml_failure_lab verify test-scaler-refit --approach bad
python -m ml_failure_lab verify test-scaler-refit --approach fixed
```

The `bad` verification exits with code 1, reporting that test data was transformed with test-specific parameters ($\mu = 11.0, \sigma = 1.0$) rather than training parameters ($\mu = 1.0, \sigma = 1.0$). The `fixed` verification exits with code 0. Tests verify that transformed test values match manual ground-truth calculations under relative and absolute tolerances of $10^{-5}$ across multiple shifted fixtures.

## Output

Exact output of `python -m ml_failure_lab run test-scaler-refit`:

```text
Did test preprocessing preserve the training scale and origin?

approach=bad | raw_test_values=[10.0, 12.0] | transformed_values=[-1.0, 1.0] | expected_transformed_values=[9.0, 11.0] | training_mean=1.0 | training_scale=1.0 | applied_mean=11.0 | applied_scale=1.0 | predictions=[0, 0] | expected_predictions=[1, 1] | reused_training_parameters=False
approach=fixed | raw_test_values=[10.0, 12.0] | transformed_values=[9.0, 11.0] | expected_transformed_values=[9.0, 11.0] | training_mean=1.0 | training_scale=1.0 | applied_mean=1.0 | applied_scale=1.0 | predictions=[1, 1] | expected_predictions=[1, 1] | reused_training_parameters=True

Requirement: Test inputs must be transformed using parameters fitted on training data.
Refitting a StandardScaler on test inputs maps [10, 12] to [-1, 1], shifting the coordinate frame so large values appear near zero. Reusing the training scaler (mean=1, scale=1) yields [9, 11], preserving the feature's meaning.

Limit: Reusing the training scaler guarantees consistent coordinates, but it does not remove underlying distribution shift or guarantee model generalization.
```

## Limits and reference

Reusing training transformers ensures consistent feature semantics between training and inference. However, consistent scaling does not eliminate covariate shift or guarantee that an estimator will generalize accurately to out-of-distribution inputs.

Reference: [Common pitfalls and recommended practices in scikit-learn](https://scikit-learn.org/stable/common_pitfalls.html).

The bad approach answers a descriptive question well: where the test rows sit relative to
their own mean and spread, or what the current file looks like on its own. It fails only when
the coordinates have to match the training space the model learned.
