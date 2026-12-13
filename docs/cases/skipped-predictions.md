# Skipped predictions inflate reported accuracy

## Question and prerequisites

Does a reported accuracy count the records a model skipped? Accuracy is the share
of correct predictions; the question is what belongs in the denominator. You need
basic NumPy arrays to follow this example.

## Original synthetic input

Ten records with binary labels: `[1, 0, 1, 1, 0, 1, 0, 0, 1, 0]`. The model
answers four of them, records 1, 3, 6 and 9, and is right on all four. The other
six records have no prediction. The predictions are matched to the original record
IDs, so the four answers sit in their own positions and the six skipped records
stay in the arrays.

No model is trained and no dataset is downloaded.

## Misleading operation and correction

The misleading report divides the four correct answers by the four answered
records: `4/4 = 1.0`, which reads as a perfect model. Nothing in that number says
that six of the ten records were never answered.

The correction divides by every record: the four correct answers out of ten give
`0.4`, and the same pass reports coverage, the answered share, which is also
`0.4`. A model that answers nothing reports 0 accuracy at 0 coverage instead of
dividing by zero.

## Run and verification

```text
python -m ml_failure_lab run skipped-predictions
python -m ml_failure_lab verify skipped-predictions --approach bad
python -m ml_failure_lab verify skipped-predictions --approach fixed
```

Measured output is `1.0` for `bad` and `0.4` accuracy at `0.4` coverage for
`fixed`. The bad verification exits 1. The fixed verification exits 0: it checks
the `0.4` accuracy at 40% coverage, and that a pass that answers nothing returns
zeros instead of dividing by zero.

## Output

Exact output of `python -m ml_failure_lab run skipped-predictions`:

```text
Does the reported accuracy count the records the model skipped?

approach=bad | accuracy=1.0
approach=fixed | accuracy=0.4 | coverage=0.4

Requirement: Reported accuracy must divide by every record, and the report must state the share answered.
The model answered 4 of 10 records and was right on all 4. Accuracy over the answered records is 1.00, which reads as a perfect model; over all 10 records it is 0.40 with 40% coverage. Matching predictions to the original record IDs is what keeps the skipped six in the denominator.

Limit: This shows the effect of one skip pattern on a small synthetic fixture. It does not say when a model is allowed to abstain, and it does not cover partial answers or probed records.
```

## Limits and reference

Coverage tells you how much of the set was answered; it does not say why the model
abstained or whether the skipped records are harder. Partial answers, several
answers per record and probed records are outside this case. A second report over
answered records only can be a valid, separate choice, as long as it states the
coverage next to it.

Reference: [scikit-learn accuracy score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html),
which divides by every sample it is given.
