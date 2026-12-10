# Post outcome feature

Four fictional events have prediction times 10, 20, 30 and 40.
The sensor measurement is recorded one tick before each prediction
and the shift number is known at that instant. A generic-looking
status code is recorded one tick later and encodes the outcome.

The same rule predicts a positive event if any supplied value reaches
3. With the later status it outputs `[0, 1, 0, 1]`, matching the
targets. After excluding the status, it outputs `[0, 0, 0, 0]`. The
drop illustrates why offline results that use later data can mislead.

Each prediction records the values actually supplied, with timestamps.
The check rejects any feature after that row's cutoff and allows one
recorded exactly at the cutoff, under the stated assumption that it is
already visible. For real data, use the ingestion or publication time
when an event timestamp predates actual availability.

```text
python -m ml_failure_lab run post-outcome-feature
python -m ml_failure_lab verify post-outcome-feature --approach bad
python -m ml_failure_lab verify post-outcome-feature --approach fixed
```

## Output

Exact output of `python -m ml_failure_lab run post-outcome-feature`:

```text
Could the scorer have observed every feature at prediction time?

approach=bad | prediction_inputs=[{'id': 0, 'prediction_time': 10, 'features': [{'name': 'sensor_level', 'available_at': 9, 'value': 0}, {'name': 'shift_index', 'available_at': 10, 'value': 0}, {'name': 'status_code', 'available_at': 11, 'value': 0}]}, {'id': 1, 'prediction_time': 20, 'features': [{'name': 'sensor_level', 'available_at': 19, 'value': 1}, {'name': 'shift_index', 'available_at': 20, 'value': 0}, {'name': 'status_code', 'available_at': 21, 'value': 4}]}, {'id': 2, 'prediction_time': 30, 'features': [{'name': 'sensor_level', 'available_at': 29, 'value': 0}, {'name': 'shift_index', 'available_at': 30, 'value': 1}, {'name': 'status_code', 'available_at': 31, 'value': 0}]}, {'id': 3, 'prediction_time': 40, 'features': [{'name': 'sensor_level', 'available_at': 39, 'value': 1}, {'name': 'shift_index', 'available_at': 40, 'value': 1}, {'name': 'status_code', 'available_at': 41, 'value': 4}]}] | predictions=[0, 1, 0, 1] | targets=[0, 1, 0, 1]
approach=fixed | prediction_inputs=[{'id': 0, 'prediction_time': 10, 'features': [{'name': 'sensor_level', 'available_at': 9, 'value': 0}, {'name': 'shift_index', 'available_at': 10, 'value': 0}]}, {'id': 1, 'prediction_time': 20, 'features': [{'name': 'sensor_level', 'available_at': 19, 'value': 1}, {'name': 'shift_index', 'available_at': 20, 'value': 0}]}, {'id': 2, 'prediction_time': 30, 'features': [{'name': 'sensor_level', 'available_at': 29, 'value': 0}, {'name': 'shift_index', 'available_at': 30, 'value': 1}]}, {'id': 3, 'prediction_time': 40, 'features': [{'name': 'sensor_level', 'available_at': 39, 'value': 1}, {'name': 'shift_index', 'available_at': 40, 'value': 1}]}] | predictions=[0, 0, 0, 0] | targets=[0, 1, 0, 1]

Requirement: Every input feature must be available at or before the prediction time.
A harmless name can hide a status that encodes a future outcome.

Limit: The threshold rule and outcomes are synthetic; this is an eligibility test.
```

## Limits and reference

A value recorded after the outcome is legitimate when the question looks backwards: explaining
why events happened, auditing a past period, or labelling a training set from a time range the
model will never score. It fails only when the model claims to act before the outcome exists.
