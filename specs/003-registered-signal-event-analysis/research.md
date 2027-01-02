# Research: Registered Signal Event Analysis

## Decisions

### Reuse the registered `fwbg analyze` path

`fwbg.cli._analyze.run_analyze` already builds analysis configurations, resolves data files, and routes analyses through `record_analysis`. `record_analysis` writes the trial and returns the card's end-exclusive cutoff before report production begins. The new mode should use this same path and include the signal file identity, horizon, direction semantics, and measurement version in its configuration.

### Reuse the shared OHLC loader

`fwbg.data.loader.load_data_aligned` supports strict observed OHLC, an end-exclusive date window, and a naive UTC datetime index. It must remain the only source of market bars for this analysis.

### Measure bar-open to fixed future close

An event can only use a bar whose open timestamp is at or after the public signal timestamp. The baseline is that selected bar's open; the endpoint is the close of the bar `horizon - 1` positions later. The signed change is `(end_close - start_open) * direction`, with direction values `long=1`, `short=-1`, and `neutral=0`. Neutral rows are reported as reference observations separately and do not enter directional summaries. This is descriptive movement, not an assumed execution price or trade return.

### Keep incomplete windows visible

Events with no eligible bar or fewer than the requested number of forward bars are counted as excluded with a reason. They are never silently dropped from the report. If multiple events map to one market bar, retain each event as a separate observation and report the mapping; do not deduplicate distinct event timestamps.

### Freeze permutation comparisons

An optional sign-label permutation test shuffles long/short labels across fixed included event changes while preserving the number of labels of each direction. It reports a one-sided upper-tail probability with plus-one correction and a caller-supplied deterministic seed. Neutral rows remain a separate reference summary and do not enter the directional test.

### Normalize timestamps conservatively

Require a single timestamp column and either offset-aware values throughout or naive timestamps with an explicit `--signal-timezone`. Normalize aware values to UTC and strip the zone only after conversion to match the market loader. Reject mixed aware/naive values, invalid timestamps, duplicate timestamps, and non-increasing event order.

### Do not add a separate performance engine

The feature reports event-level price deltas and descriptive count/mean/median/standard deviation only. It adds no fills, fees, position sizing, equity, Sharpe, drawdown, or strategy verdicts. If a later strategy is proposed, evaluate it through the already registered FWBG run path.

## Alternatives considered

- **Extend `EventStudy`**: rejected because it selects range breakouts from OHLC and may compute stop/re-entry barrier outcomes; external timestamped signals have different semantics and should not be coupled to breakout logic.
- **Standalone study script computes outcomes**: rejected because it would bypass the required registered analyzer and risk duplicating analysis logic outside FWBG.
- **Use next-bar close as the baseline**: rejected because the specification requires the first eligible bar open and a reproducible fixed window; the CLI label must make this descriptive convention explicit.

## Known source behavior

- Market loader timestamps are naive UTC.
- `apply_date_window` uses `[start_date, end_date)`.
- `record_analysis` records before invoking its report producer and supplies the card cutoff.
- Existing `tests/exploration/test_events.py` has hand-calculated range-breakout cases, but those test a separate event definition.

## Risks to cover in implementation

- Clarify horizon indexing in code and output as exactly `horizon` bars including the starting bar.
- Require a complete forward window before reporting a value.
- Ensure signal events at the cutoff are excluded before any post-cutoff price is inspected.
- Avoid interpreting a descriptive price change as a tradable strategy result.
