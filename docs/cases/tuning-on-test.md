# Tuning on the final test set

## Question

Was the hyperparameter chosen without using the final test records?

A hyperparameter is a setting chosen before fitting, such as the number of neighbours `k` in a nearest-neighbour classifier. Model selection compares candidate settings. If that comparison uses the same records that produce the reported score, the report describes the best candidate on those records instead of an estimate for a procedure chosen without them.

## The fixture

The case generates 100 synthetic records with six features, four of them informative, and holds out 25 stratified test records. The candidate grid is `k` in 1, 3, 5, 7, 9, 15 and 25 for `KNeighborsClassifier`.

## Incorrect approach

Fit every `k` on the training rows, score it on the final test rows and keep the `k` with the highest test accuracy. The reported number is the maximum over the grid, and the final test records participated in choosing it.

## Correction

Split the training rows into a fit part and a validation part. Choose `k` by validation accuracy, refit on all training rows, then score the final test set once. The validation IDs are disjoint from the test IDs by construction.

The code records the exact row IDs used for selection. The check rejects any overlap between those IDs and the final test IDs. It does not assert that the corrected score is lower: with a small test set, the corrected protocol can report a worse score even when the selection was honest.

```text
python -m ml_failure_lab run tuning-on-test
python -m ml_failure_lab verify tuning-on-test --approach bad
python -m ml_failure_lab verify tuning-on-test --approach fixed
```

## Output

Exact output of `python -m ml_failure_lab run tuning-on-test`:

```text
Did the final test records choose the hyperparameter they then report?

approach=bad | selected_k=3 | selection_accuracy=0.76 | test_accuracy=0.76 | test_rows_used_for_selection=25
approach=fixed | selected_k=1 | selection_accuracy=0.8947 | test_accuracy=0.68 | test_rows_used_for_selection=0

Requirement: Select hyperparameters on records disjoint from the final test set.
The bad approach scans the k grid on the test set, so its reported score is the maximum of several test evaluations. The fixed approach chooses k on a validation split of the training rows and scores the test set once. The requirement is about which records influenced the choice, not which score happens to be larger.

Limit: One synthetic split illustrates the selection boundary. It does not prove that validation or cross-validation always estimates generalization better, and a single test score remains a noisy estimate.
```

## Limits and reference

One synthetic split and one small grid illustrate the boundary. The example does not show that validation or cross-validation always estimates generalization better, and a single test score remains a noisy estimate. Selecting among many candidates on validation data can itself overfit the validation split; nested selection addresses that in larger studies.

The mechanism is described in [scikit-learn's common pitfalls chapter](https://scikit-learn.org/stable/common_pitfalls.html). This project uses its own synthetic fixture, grid and membership check.
