# Find a contribution

## Start here

- [#4: Keep features and labels aligned when shuffling](https://github.com/sricharanreddycheruku/ml-failure-lab/issues/4) — a small Python case about row IDs and permutations. Show the label for each row before and after shuffling, and test that the corrected shuffle keeps the pairs together.
- [#8: Try the setup on a fresh Linux environment](https://github.com/sricharanreddycheruku/ml-failure-lab/issues/8) — follow the README and record the commands and results. If you find a reproducible setup problem, propose a fix. If everything works, a comment with your results is enough.

These are starting points. For more options, browse the [open issues](https://github.com/sricharanreddycheruku/ml-failure-lab/issues?q=is%3Aissue+is%3Aopen) or [good first issues](https://github.com/sricharanreddycheruku/ml-failure-lab/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22).

## Check whether someone is already working on it

Read the issue comments, check the assignee, and look for linked pull requests before starting. An agreed plan in the comments means the issue is taken even when there is no assignee. For example, someone has already agreed to work on [the positive-class probability case (#11)](https://github.com/sricharanreddycheruku/ml-failure-lab/issues/11).

## See what a finished case looks like

- [Group leakage](cases/group-leakage.md) shows how repeated entities can inflate test accuracy.
- [Numeric feature order](cases/numeric-feature-order.md) shows why keeping the same columns is not enough if their order changes.
- [Subgroup reporting](cases/subgroup-reporting.md) shows how an overall score can hide poor results in one group.

## From an idea to a pull request

For a new case, comment with your input, the mistake you want to demonstrate, and the condition your check will enforce. Once the scope is agreed, use [CONTRIBUTING.md](https://github.com/sricharanreddycheruku/ml-failure-lab/blob/main/CONTRIBUTING.md) and the [case template](https://github.com/sricharanreddycheruku/ml-failure-lab/blob/main/templates/case/README.md). Keep the runnable example, explanation, and tests together. Add the registry entry and README link with small edits.

In the PR, show the measured output, explain what the example can establish, and include your development check results.
