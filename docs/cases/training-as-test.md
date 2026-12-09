# Training as test

The fixture has 64 unique numeric values and seeded random binary
labels. Split the record IDs into 48 fit rows and 16 holdout rows.
The unrestricted decision tree sees only fit rows when it trains.

The misleading report reuses the 48 fit IDs and labels its 1.0 accuracy
as a holdout result. The corrected report keeps the explicitly labelled
training score and calculates a second score on the 16 held-out IDs.

Verification checks the actual indices used for both operations. It
accepts reporting training accuracy as training accuracy. It rejects
overlap when a score claims unseen-record evaluation. It does not rely
on a minimum gap between the two scores. With real data, a disjoint ID
check still needs to account for groups and repeated copies.

```text
python -m ml_failure_lab run training-as-test
python -m ml_failure_lab verify training-as-test --approach bad
python -m ml_failure_lab verify training-as-test --approach fixed
```

## Output

Exact output of `python -m ml_failure_lab run training-as-test`:

```text
Did the generalization estimate use records unseen during fit?

approach=bad | fit_ids=[8, 31, 30, 59, 14, 21, 47, 42, 11, 63, 56, 41, 23, 49, 15, 29, 0, 6, 3, 38, 53, 61, 60, 20, 39, 37, 10, 1, 57, 34, 4, 44, 52, 32, 48, 28, 45, 24, 18, 7, 33, 12, 13, 55, 17, 27, 16, 25] | evaluation_ids=[8, 31, 30, 59, 14, 21, 47, 42, 11, 63, 56, 41, 23, 49, 15, 29, 0, 6, 3, 38, 53, 61, 60, 20, 39, 37, 10, 1, 57, 34, 4, 44, 52, 32, 48, 28, 45, 24, 18, 7, 33, 12, 13, 55, 17, 27, 16, 25] | claimed_holdout_accuracy=1.0
approach=fixed | fit_ids=[8, 31, 30, 59, 14, 21, 47, 42, 11, 63, 56, 41, 23, 49, 15, 29, 0, 6, 3, 38, 53, 61, 60, 20, 39, 37, 10, 1, 57, 34, 4, 44, 52, 32, 48, 28, 45, 24, 18, 7, 33, 12, 13, 55, 17, 27, 16, 25] | evaluation_ids=[9, 46, 26, 40, 51, 54, 43, 58, 50, 2, 19, 22, 5, 62, 36, 35] | training_accuracy=1.0 | held_out_accuracy=0.3125

Requirement: An evaluation labelled held out uses IDs absent from the fit input.
An unrestricted tree can memorize training rows with random labels.

Limit: A single synthetic split cannot establish a general accuracy gap.
```
