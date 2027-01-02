# CLI Contract: Descriptive Signal Event Analysis

## Invocation

```text
fwbg analyze MARKET_OHLC.csv --signal-file EVENTS.csv --event-horizon N
  [--signal-timezone IANA_ZONE]
  [--sign-permutations N --permutation-seed SEED]
  --research-id S-NNNN --note TEXT [--reason TEXT] [--check]
```

`--signal-file` and `--event-horizon` are required together. Exactly one market OHLC file is required. `--event-horizon` is a positive integer and includes the first eligible bar. `--signal-timezone` applies only when all signal timestamps are naive; offset-aware timestamps are converted to UTC.

`--sign-permutations` optionally runs a deterministic one-sided upper-tail test by permuting long/short labels across included event changes while preserving their counts. It excludes neutral rows and assumes directional labels are exchangeable across included events under the null, conditional on their observed counts. `--permutation-seed` defaults to 0.

`--check` validates the same canonical configuration and research gate as a real analysis, then exits without reading market or signal contents, writing a report, or recording a trial.

## Event input

CSV header must include unique `timestamp,direction` column names; `event_id` is optional. Each timestamp must include a full calendar date and time, valid UTC-offset minutes, and no more than nine fractional-second digits. Directions are `long`, `short`, or `neutral`. Rows must have strictly increasing timestamps. Events at or after the register cutoff are outside the analysis: the loader stops at the first event timestamp at the cutoff and does not inspect later rows.
When the registered analysis window has a start date, events before that inclusive start boundary are omitted; they are not mapped to the first in-window bar.

## Measurement

For each in-window event, choose the first bar with timestamp greater than or equal to the event timestamp. Include the starting bar in the horizon. For an included event, report raw change `end_close - start_open`. Long direction-adjusted change equals raw change; short equals its negative; neutral direction-adjusted change is null. A neutral summary uses raw changes and stays separate from long/short summaries.

## Output and register behavior

An admitted analysis writes `<SYMBOL>.signal-events.json` beneath the register-owned trial report directory. It reports each event, included/excluded counts, horizon, direction summaries, and an explicit descriptive-only notice. No execution or performance statistic is produced. The analysis is registered before either the event CSV or OHLC contents are read. Development reads use the card's exclusive cutoff.

## Errors

Malformed headers, unsupported directions, duplicate or unordered timestamps, unresolvable timezones, invalid OHLC, nonpositive horizon, missing register card/note, duplicate configuration without `--reason`, and incompatible analyzer options fail with a clear error.
