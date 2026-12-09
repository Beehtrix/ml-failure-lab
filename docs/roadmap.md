# Roadmap

The collection has 19 runnable cases, listed in the [README](https://github.com/sricharanreddycheruku/ml-failure-lab/blob/main/README.md#available-cases). The goal is still a small set that learners can run and contributors can review without heavyweight setup.

## Cases not yet implemented

| Proposed case | Requirement to expose |
|---|---|
| Exact duplicates across a split | A test of genuinely new records cannot contain the same canonical record in training |
| Categorical encoding mismatch | Learned category columns must mean the same thing during training and prediction |
| Independent shuffling of features and labels | Feature rows and their labels must retain the same identity |
| Threshold chosen from final test labels | Threshold selection needs development data, separate from final evaluation |
| Reusing test data to choose hyperparameters | The final test data must stay outside model selection |
| Scaled target metrics in the wrong units | Reported error units must match the target's declared units |

These are proposals. Agree on the prediction task and fixture in an issue before writing a case. A split that is inappropriate for one task can be appropriate for another.

Find suggested fixtures, prerequisites and acceptance checks in the [contribution map](contribution-map.md), and check the [open issues](https://github.com/sricharanreddycheruku/ml-failure-lab/issues) and their comments before choosing work.

## Contribution experience

Improve setup instructions using actual fresh-environment failures. Keep the case template short. Add useful boundary tests and keep numerical checks stable across the supported environments.

More framework-specific cases may follow when learners or contributors need them.

Keep examples on small public or synthetic data. A passing collection is not an automatic audit of somebody else's ML project.
