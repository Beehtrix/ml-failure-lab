# Subgroup reporting

A synthetic binary classification fixture has 20 rows in group A and four
rows in group B. Each group contains both classes. The masks come from
declared group membership, keyed by row ID. Accuracy is the fraction of
predictions equal to the target on the selected IDs.

| Report | Overall | A | B |
| --- | ---: | ---: | ---: |
| Aggregate only | 20/24 (83.3%) | missing | missing |
| With group support | 20/24 (83.3%) | 20/20 | 0/4 |

The aggregate alone cannot reveal where the four mistakes fell. An empty
requested group returns support zero and a missing score, because no
accuracy can be measured for it. The verification requires both group
scores and checks that their supports account for the whole test set.

Four examples are too few to generalize about a real subpopulation. Choose
groups before looking at outcomes and report uncertainty with real samples.

```text
python -m ml_failure_lab run subgroup-reporting
python -m ml_failure_lab verify subgroup-reporting --approach bad
python -m ml_failure_lab verify subgroup-reporting --approach fixed
```

## Output

Exact output of `python -m ml_failure_lab run subgroup-reporting`:

```text
Does the evaluation describe both predefined groups?

approach=bad | count=24 | accuracy=0.8333333333333334 | groups={}
approach=fixed | count=24 | accuracy=0.8333333333333334 | groups={'A': {'support': 20, 'accuracy': 1.0}, 'B': {'support': 4, 'accuracy': 0.0}}

Requirement: Report support and accuracy for both declared groups.
Twenty correct predictions hide four errors concentrated in group B.

Limit: Small group scores here illustrate reporting, not population performance.
```

## Limits and reference

One aggregate number is the right answer when the only question is how many predictions were
correct in total, and as a first sanity check before any breakdown exists. The requirement
starts when a reader will use the score to judge the procedure for a named group.
