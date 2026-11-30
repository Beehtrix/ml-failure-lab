# Positive class column

## Question and prerequisites

Do predicted event probabilities correspond to the declared positive class? Binary estimators in scikit-learn return a two-dimensional array from `predict_proba(X)` where columns correspond to `model.classes_`. A common anti-pattern is unconditionally extracting the second column (`[:, 1]`) under the assumption that it always represents the positive event of interest. When the positive class is mapped to column 0 or classes are not `[0, 1]`, this slices the wrong class probability. You need basic familiarity with classification probabilities and `predict_proba` to follow this example.

## Original synthetic input

The training fixture fits a `LogisticRegression` on synthetic observations with non-standard labels:

$$y \in \{2, 7\}$$

The training data separates class 2 (negative feature values) and class 7 (positive feature values). The estimator learns:

$$\text{model.classes\_} = [2, 7]$$

Here, class 2 occupies column index 0, and class 7 occupies column index 1. The declared event of interest is class 2.

## Misleading operation and correction

In the incorrect workflow, code unconditionally selects column 1:

$$\text{probs}_{\text{bad}} = \text{model.predict\_proba}(X)[:, 1]$$

This extracts $P(Y=7)$ while labeling and interpreting the output as $P(Y=2)$, inverting the probability spectrum. For an observation with feature $x = -2.0$ where $P(Y=2) \approx 0.9095$ and $P(Y=7) \approx 0.0905$, the bad approach outputs $0.0905$ for class 2.

The correction resolves the column index of the declared positive class from `model.classes_`:

```python
target_index = list(model.classes_).index(declared_positive_class)
probs_fixed = model.predict_proba(X)[:, target_index]
```

This dynamically checks the model's actual class ordering, ensuring that $P(Y=2)$ is selected regardless of column order, and raises a descriptive `ValueError` if the requested class does not exist in `model.classes_`.

## Run and verification

```text
python -m ml_failure_lab run positive-class-column
python -m ml_failure_lab verify positive-class-column --approach bad
python -m ml_failure_lab verify positive-class-column --approach fixed
```

The `bad` verification exits with code 1, reporting that probabilities were extracted for column 1 (class 7) when the declared positive class 2 is at column 0. The `fixed` verification exits with code 0. Tests verify that extracted probabilities match manual ground-truth values across both class indices and reject invalid inputs.

## Limits and reference

Dynamically resolving the probability column guarantees that downstream metrics and ranking operate on the intended class. However, it does not guarantee that predicted probabilities are well-calibrated.

References:
- [sklearn.linear_model.LogisticRegression.predict_proba](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html#sklearn.linear_model.LogisticRegression.predict_proba)
- [scikit-learn Model Evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
