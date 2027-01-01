# Implementation Plan: Registered Signal Event Analysis

**Branch**: `feat/registered-event-analysis` | **Date**: 2027-01-01 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/003-registered-signal-event-analysis/spec.md`

## Summary

Add a descriptive `fwbg analyze` mode for timestamped directional signals. It will normalize signal timestamps to the loader's naive UTC convention, select the first market bar open at or after each signal, and report direction-adjusted open-to-forward-close changes for a fixed bar horizon. The mode records a stable configuration through the existing private research gate before loading data and applies the card's exclusive cutoff. It does not simulate trades or calculate costs or performance.

## Technical Context

**Language/Version**: Python 3.11+
**Primary Dependencies**: pandas, numpy, existing FWBG research and data modules
**Storage**: CSV inputs and JSON report; private research ledger
**Testing**: pytest with hand-calculated unit and CLI fixtures
**Target Platform**: Existing FWBG CLI environments
**Project Type**: Python package and CLI
**Performance Goals**: Linear pass over event timestamps and sorted bar timestamps; no material cost beyond loading the supplied series
**Constraints**: Gate and record before any data is read; use only the shared data loader; never emit simulated fills, costs, sizing, P&L, equity, or tradable-performance metrics; existing analyze modes remain compatible
**Scale/Scope**: One event CSV and one OHLC file per invocation, with event-level and aggregate descriptive output

## Constitution Check

- Registered analysis uses the private research register and card cutoff before data is loaded.
- Study inputs provide signals only; all price windows use existing FWBG OHLC loading. No separate execution or performance engine is introduced.
- Private research hypotheses and findings stay outside this public repository.
- Existing range-breakout and MFE/MAE paths remain unchanged.

## Reuse

- **Reuse:** `fwbg.data.loader.load_data_aligned` for unified OHLC loading and date windows; `record_analysis`/research gate for registration before reading data; existing CLI file resolution and JSON report output.
- **Extend:** `fwbg.cli._analyze` with a separate registered event-analysis mode; `fwbg.research.analysis` with a stable fingerprint for event file, direction, horizon, and measurement rule; analysis reports with auditable event counts and forward changes.
- **New:** a small descriptive measurement function for timestamped signals, first eligible bar, and fixed forward horizons; hand-calculation tests for time boundaries, direction, incomplete horizons, and cutoff.

The existing `EventStudy` breakout modules remain responsible for their own question: they select events from OHLC conditions and include barrier diagnostics. The missing part for external point-in-time signals is the simple registered measurement path needed for the next FOMC step.

## Project Structure

```text
src/fwbg/
├── cli/_analyze.py                  # Add signal-analysis CLI options and gated dispatch
├── exploration/signal_events.py     # New descriptive event observations and summaries
├── research/analysis.py             # Extend analysis configuration identity if needed
└── data/loader.py                   # Reuse existing ordered, windowed OHLC loader

tests/
├── exploration/test_signal_events.py # Hand-calculated measurement and validation cases
└── test_cli_analyze.py               # Registered CLI integration and cutoff cases
```

**Structure Decision**: Keep this feature in the existing analysis CLI and exploration package. The core measurement is a standalone descriptive function so it can be tested independently, while registration and file loading stay in the current CLI path.

## Implementation Sequence

1. Define strict signal CSV parsing and timestamp normalization, with duplicate/order/direction validation.
2. Implement event-to-bar alignment and fixed-horizon descriptive observations; specify incomplete event handling.
3. Add CLI options and ensure `record_analysis` is called before either signal or market data is loaded; include all relevant inputs in the configuration fingerprint.
4. Add machine-readable JSON and concise terminal summary explicitly labeled descriptive.
5. Add hand-calculated unit tests and CLI tests proving gate-before-read, cutoff exclusion, exact-boundary alignment, and unchanged legacy modes.
6. Run targeted feature tests and review the diff before opening a PR.

## Complexity Tracking

No constitution violations or additional architectural layers are required.
