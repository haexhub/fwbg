# Plugin Spec — utc_session_reversal

**Kind**: indicator  •  **Version**: 1.0.0

## Capability

For two complementary daily UTC sessions, mark the long-session boundary and
the reversal-session boundary. At the reversal-session boundary, use the
return of the previous complete session with the same start and end hours:
long after a negative return, short after a positive return, and flat after a
zero or incomplete return. The complementary session is always long.

## Timing

Input timestamps identify bar opens. A decision is attached to the bar whose
close lands exactly on a session boundary. The signal uses only bars from the
previous completed reversal session. Since that close determines the signal,
`signal_exit.entry_delay=1` fills at the next bar's open. `entry_delay=0` is
available only for strategies that explicitly assume a close-auction order.
When a boundary exits one side and signals the other, the old position closes
at the boundary bar's close and the new position enters at the following
bar's open when `entry_delay=1`.
If a data gap skips one boundary, the transition is emitted at the first
available bar close after that boundary; execution then starts at the following
open. If a gap skips multiple boundaries, both exit flags are emitted without a
new position, so the state returns to flat. The first output row is NaN,
consistent with the indicator contract.

## Outputs

- `utc_session_long`: enter or retain the long side at either a negative-return
  reversal boundary or the complementary-session boundary.
- `utc_session_short`: enter the short side at a positive-return reversal
  boundary.
- `utc_session_exit_long`: close a long at a positive-return reversal boundary
  or an incomplete/zero-return boundary.
- `utc_session_exit_short`: close a short at a negative-return reversal
  boundary, a complementary-session boundary, or an incomplete/zero-return
  boundary.

## Parameters

- `reversal_start_hour` (int, default `0`): UTC start of the session whose
  previous return determines the next position.
- `reversal_end_hour` (int, default `12`): UTC end of that session and start
  of the complementary always-long session.
- `bar_minutes` (int, default `60`): bar interval; it must divide one day and
  the reversal session must contain a whole number of bars. Both session
  boundary hours must align exactly to that interval (`hour * 60` must be
  divisible by `bar_minutes`).

The previous session must have every expected bar and finite open and close
values. An incomplete session produces no directional entry at the next
reversal boundary and emits both exit flags.

Input bar timestamps must align exactly to their configured interval; seconds
and subsecond offsets are rejected. This prevents an offset bar from being
mistaken for a session-boundary close.
