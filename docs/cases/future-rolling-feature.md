# Future observations in a rolling feature

Can a three-observation mean be computed before the current observation arrives?
You only need to know how to take an average and read a time-ordered list.

## Prediction timing and fixture

A rolling mean averages a window that moves through a series. Here a prediction
at time `t` happens at the start of that time step. The observation `y[t]`
arrives at the end, so only observations with timestamps strictly before `t`
can contribute to the feature.

The original synthetic fixture has a jump from 8 to 38 at time 4.

| Time | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Observation | 2 | 4 | 6 | 8 | 38 | 40 | 42 |

## Centered and trailing windows

The centered mean at time `t` averages `y[t-1]`, `y[t]`, and `y[t+1]`.
For example, at time 3 it averages `(6 + 8 + 38) / 3`. Its value already
reflects the jump at time 4, even though the time 3 prediction happens before
either the time 3 or time 4 observation arrives.

The corrected mean uses the three preceding observations, `y[t-3]`,
`y[t-2]`, and `y[t-1]`. At time 3 this gives `(2 + 4 + 6) / 3 = 4`.
Time 5 is the first prediction that can use the observation from time 4.

| Prediction time | Centered source times | Centered mean | Trailing source times | Trailing mean |
|---|---|---:|---|---:|
| 3 | 2, 3, 4 | 17.3333 | 0, 1, 2 | 4 |
| 4 | 3, 4, 5 | 28.6667 | 1, 2, 3 | 6 |
| 5 | 4, 5, 6 | 40 | 2, 3, 4 | 17.3333 |

Both approaches omit a prediction time if the window is incomplete. The trailing
mean skips times 0 through 2 while it accumulates three previous observations.
The centered mean skips times 0 and 6 because it needs a neighbor on each side.

## Run and verify

```text
python -m ml_failure_lab run future-rolling-feature
python -m ml_failure_lab verify future-rolling-feature --approach bad
python -m ml_failure_lab verify future-rolling-feature --approach fixed
```

The run prints each mean with the zero-based indices and timestamps of the
observations it averaged. Verification rejects any source timestamp greater than
or equal to its prediction time. The centered workflow exits with code 1 and
identifies the current and future observations used at time 1. The trailing
workflow exits with code 0. The tests also change the observations from each
eligible prediction time onward and check that its trailing feature is unchanged.
The table rounds means to four decimal places. Tests allow an absolute difference
of `1e-12` for means with a fractional result to account for floating-point rounding.

## Output

Exact output of `python -m ml_failure_lab run future-rolling-feature`:

```text
Can a rolling mean be computed before the current observation arrives?

approach=bad | prediction_time=1 | source_indices=[0, 1, 2] | source_times=[0, 1, 2] | mean=4
approach=bad | prediction_time=2 | source_indices=[1, 2, 3] | source_times=[1, 2, 3] | mean=6
approach=bad | prediction_time=3 | source_indices=[2, 3, 4] | source_times=[2, 3, 4] | mean=17.333333333333332
approach=bad | prediction_time=4 | source_indices=[3, 4, 5] | source_times=[3, 4, 5] | mean=28.666666666666668
approach=bad | prediction_time=5 | source_indices=[4, 5, 6] | source_times=[4, 5, 6] | mean=40
approach=fixed | prediction_time=3 | source_indices=[0, 1, 2] | source_times=[0, 1, 2] | mean=4
approach=fixed | prediction_time=4 | source_indices=[1, 2, 3] | source_times=[1, 2, 3] | mean=6
approach=fixed | prediction_time=5 | source_indices=[2, 3, 4] | source_times=[2, 3, 4] | mean=17.333333333333332
approach=fixed | prediction_time=6 | source_indices=[3, 4, 5] | source_times=[3, 4, 5] | mean=28.666666666666668

Requirement: Every observation used must have a timestamp before prediction time.
The centered mean at time 3 already reflects the jump at time 4. The trailing mean first reflects the jump at time 5. Prediction times without a complete window are omitted.

Limit: This fixture assumes each observation arrives at the end of its timestamp. Real delays require actual availability times. Centered means can be used for retrospective smoothing once all source observations have arrived.
```

## Limits

The check assumes that the observation timestamps determine when the values
become available. Systems with reporting delays need actual arrival times.
The window counts observations, so gaps between timestamps can change the
time span it covers. A centered mean is useful for retrospective smoothing
after all observations in the window have arrived. The experiment isolates
feature availability for one forecasting task.

For another example of shifting the inputs before calculating rolling features,
see [scikit-learn's lagged features example](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html).
