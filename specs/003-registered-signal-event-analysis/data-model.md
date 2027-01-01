# Data Model: Registered Signal Event Analysis

## Event Signal CSV

| Field | Type | Rule |
|---|---|---|
| `timestamp` | ISO timestamp | Required; ordered strictly ascending; unique; explicit UTC offset or interpreted with the required CLI timezone |
| `direction` | enum | Required; one of `long`, `short`, `neutral` |
| `event_id` | string | Optional; if absent, stable row number is used in the report |

## Market Bar

Loaded via `load_data_aligned(..., require_ohlc=True, start_date=window_start, end_date=cutoff)`. The start date is inclusive and the register cutoff is exclusive. The datetime index is naive UTC and must be strictly increasing. Required numeric fields: `O`, `H`, `L`, `C`.

## Event Observation

| Field | Meaning |
|---|---|
| `event_id` | Source identifier or stable row number |
| `signal_timestamp_utc` | Normalized timestamp |
| `direction` | `long`, `short`, or `neutral` |
| `start_bar_timestamp_utc` | First market bar open timestamp at or after signal time |
| `start_open` | Open of the selected starting bar |
| `end_bar_timestamp_utc` | Close timestamp label of the final bar in the fixed window |
| `end_close` | Close of the final bar |
| `raw_price_change` | `end_close - start_open` |
| `direction_adjusted_change` | Raw change multiplied by +1 for long or -1 for short; null for neutral |
| `status` | `included`, `no_eligible_bar`, or `incomplete_horizon` |

The horizon counts bars including the selected starting bar. An included event therefore ends at `start_index + horizon - 1`.

## Aggregate Summary

Long and short summaries report `count`, `mean`, `median`, and sample standard deviation of direction-adjusted changes. Neutral reference rows report the same statistics over raw price changes and never enter the directional summaries. Exclusions are reported by status. Empty groups use `null` statistics and count zero.

When sign permutations are requested, the report also contains the observed mean direction-adjusted change and one-sided upper-tail probability from seeded shuffles of the included long/short labels. Each shuffle preserves the observed label counts and all event price changes; neutral events are excluded. Interpretation assumes the directional labels are exchangeable across included events under the null, conditional on their observed counts. The plus-one correction is `(exceedances + 1) / (permutations + 1)`.

## Registered Analysis Identity

The research trial configuration includes analysis name/version, event signal path, event file fingerprint where supported by existing register conventions, market symbol/path identity, requested horizon, signal timezone, and measurement definition. The analysis uses the card cutoff as an exclusive end date.
