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
