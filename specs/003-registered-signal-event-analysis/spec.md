# Feature Specification: Registered Signal Event Analysis

**Feature Branch**: `feat/registered-event-analysis`

**Created**: 2027-01-01

**Status**: Draft

**Input**: User description: Add a registered descriptive event-analysis path so researchers can measure market moves after a timestamped external signal before evaluating a strategy.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Measure a signal response before trading (Priority: P1)

A researcher supplies market bars and a timestamped event signal with direction, then measures the price response over a predeclared forward horizon. The output describes the market phenomenon and does not present event returns as executable strategy performance.

**Why this priority**: FWBG requires event diagnostics before a strategy run, but its existing event analysis only covers range breakouts.

**Independent Test**: A small hand-calculated series with two event times and directions produces the exact expected event-level forward price changes and count.

**Acceptance Scenarios**:

1. **Given** a valid event timestamp, direction, ordered OHLC bars, and a positive horizon, **When** the registered analysis runs, **Then** it reports the direction-adjusted forward price change from the first eligible post-signal bar through the fixed horizon.
2. **Given** an event that occurs between bar opens, **When** the analysis runs, **Then** it does not use a bar that began before the signal became public.
3. **Given** multiple events with complete forward windows, **When** the analysis runs, **Then** it reports each event separately and descriptive aggregate summaries with the observation count.

### User Story 2 - Respect the research register and cutoff (Priority: P1)

A researcher associates the analysis with an active research card and note. The analysis uses only observations before that card's cutoff and is recorded in the private research ledger.

**Why this priority**: Event analysis is part of the strategy research process and must preserve point-in-time development and holdout separation.

**Independent Test**: A card with a known cutoff records a development analysis and excludes event observations at or after the cutoff.

**Acceptance Scenarios**:

1. **Given** an active card, required analysis note, and data containing events on both sides of its cutoff, **When** development analysis runs, **Then** only pre-cutoff events contribute to results and the analysis is recorded.
2. **Given** missing card metadata or a repeated identical analysis without a reason, **When** the analysis is requested, **Then** the research gate refuses it before calculating statistics.

### User Story 3 - Reject ambiguous event inputs (Priority: P2)

A researcher gets a clear error when the signal file has invalid timestamps, duplicate events, unsupported directions, or no usable forward bars.

**Why this priority**: Ambiguous alignment can create look-ahead or silently omit observations.

**Independent Test**: Each malformed fixture is rejected with a field-specific error and no trial is counted as a successful analysis.

**Acceptance Scenarios**:

1. **Given** duplicate or unordered event timestamps, **When** the analysis runs, **Then** it rejects the input rather than choosing an implicit order.
2. **Given** a signal timestamp with no complete forward horizon, **When** the analysis runs, **Then** that event is excluded with a reported exclusion count.
3. **Given** a direction other than long, short, or neutral, **When** the analysis runs, **Then** it rejects the event input.

### Edge Cases

- An event is timestamped exactly at a bar open; the selected starting price must be available no earlier than the event timestamp.
- The last events in the data have incomplete forward windows and must be counted as excluded.
- An event signal file contains timezone-naive timestamps or timestamps with mixed zones.
- Several events map to one market bar.
- There are no events after applying the research cutoff.
- A zero-direction reference event is present and must not enter directional summaries.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The system MUST accept a timestamped directional event series alongside ordered market bars.
- **FR-002**: The system MUST validate event ordering, uniqueness, timezone handling, supported directions, and forward-window completeness before calculating results.
- **FR-003**: The system MUST begin the measured price window at the first bar price that is observable after the event timestamp and MUST never use a bar that began before the signal became available.
- **FR-004**: The system MUST report event-level direction-adjusted price changes and descriptive summaries with the number of included and excluded events.
- **FR-005**: The system MUST label the output as descriptive event evidence and MUST NOT calculate or claim fills, transaction costs, sizing, profit and loss, equity curves, or tradable performance.
- **FR-006**: The system MUST pass through the existing private research register gate, record the analysis with its research card and note, and restrict development inputs to observations before the card cutoff.
- **FR-006a**: When the registered analysis window has a start date, signal events before that inclusive start boundary MUST be excluded so they cannot be mapped to the first in-window market bar.
- **FR-007**: The system MUST preserve the existing range-breakout analysis behavior.
- **FR-008**: The system MUST provide deterministic, hand-calculable analysis behavior for a fixed input series and horizon.
- **FR-009**: When requested, the system MUST provide a deterministic one-sided sign-label permutation test that preserves event price changes and the observed long/short counts; neutral events MUST stay outside this test, and the output MUST state its conditional label-exchangeability assumption.

### Key Entities *(include if feature involves data)*

- **Event Signal**: A publicly available event timestamp, direction, and optional identifier.
- **Market Bar**: An ordered timestamp and OHLC values used to describe price movement after the event.
- **Event Observation**: One event's selected post-signal start, horizon end, direction-adjusted price change, and inclusion/exclusion status.
- **Registered Analysis**: The event analysis linked to a research card, cutoff, configuration, and note in the private register.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Hand-calculated fixtures match all event-level start prices, horizon endpoints, and direction-adjusted changes exactly within floating-point tolerance.
- **SC-002**: No input event can influence a price measurement before its timestamp; the boundary fixtures prove the first eligible bar selection.
- **SC-003**: Development analysis outputs contain no event at or after the registered card cutoff.
- **SC-004**: Malformed event inputs fail clearly and do not produce successful analysis results.
- **SC-005**: Existing range-breakout analysis behavior remains unchanged on its current fixtures.

## Assumptions

- Event inputs are produced by study code as data and signals; study code does not calculate strategy execution or performance.
- Input event timestamps use explicit UTC offsets or a declared timezone that can be normalized to UTC.
- A descriptive price change is measured from the first market bar open at or after the signal timestamp to a fixed future bar close; it is not a fill or a trade return.
- The existing research register and CLI analysis recording path remain the authority for cutoff enforcement and trial records.
- Holdout analysis is out of scope for the initial feature; development analyses are limited to data before the card cutoff.
