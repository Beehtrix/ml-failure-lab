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
