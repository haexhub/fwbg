"""Signal flags for configurable, complementary UTC sessions.

At the configured reversal-session boundary, the previous complete session's
return determines the next direction. The complementary session emits a long
signal. Decisions use a completed bar close and should normally fill at the
next bar's open with ``signal_exit.entry_delay=1``.
"""

from typing import Any

import numpy as np
import pandas as pd

from fwbg_sdk import BaseIndicator, register_indicator

OUTPUT_COLUMNS = (
    "utc_session_long",
    "utc_session_short",
    "utc_session_exit_long",
    "utc_session_exit_short",
)


@register_indicator("utc_session_reversal")
class UTCSessionReversalIndicator(BaseIndicator):
    """Emit entry and exit flags for two complementary daily UTC sessions."""

    name = "utc_session_reversal"
    version = "1.0.0"

    def compute(
        self,
        df: pd.DataFrame,
        reversal_start_hour: int = 0,
        reversal_end_hour: int = 12,
        bar_minutes: int = 60,
        **params: Any,
    ) -> pd.DataFrame:
        """Return boundary flags using only completed, contiguous prior sessions."""
        if not 0 <= reversal_start_hour < 24 or not 0 <= reversal_end_hour < 24:
            raise ValueError("session hours must be between 0 and 23")
        if reversal_start_hour == reversal_end_hour:
            raise ValueError("session boundaries must differ")
        if bar_minutes < 1 or 1440 % bar_minutes:
            raise ValueError("bar_minutes must divide 1440")
        duration_hours = (reversal_end_hour - reversal_start_hour) % 24
        duration_minutes = duration_hours * 60
        if duration_minutes == 0 or duration_minutes % bar_minutes:
            raise ValueError("session duration must contain whole bars")
        if (
            reversal_start_hour * 60 % bar_minutes
            or reversal_end_hour * 60 % bar_minutes
        ):
            raise ValueError("session boundaries must align to bar intervals")

        timestamps = pd.DatetimeIndex(df.index)
        if timestamps.tz is None:
            timestamps = timestamps.tz_localize("UTC")
        else:
            timestamps = timestamps.tz_convert("UTC")
        timestamps = timestamps.tz_localize(None)
        if timestamps.has_duplicates or not timestamps.is_monotonic_increasing:
            raise ValueError("bar timestamps must be unique and increasing")
        if any(
            timestamp.second != 0
            or timestamp.microsecond != 0
            or timestamp.nanosecond != 0
            or (timestamp.hour * 60 + timestamp.minute) % bar_minutes != 0
            for timestamp in timestamps
        ):
            raise ValueError("bar timestamps must align to exact interval boundaries")

        required = {"O", "C"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"missing OHLC columns: {sorted(missing)}")
        opens = pd.Series(df["O"].to_numpy(dtype=float), index=timestamps)
        closes = pd.Series(df["C"].to_numpy(dtype=float), index=timestamps)
        index_set = set(timestamps)
        bar_delta = pd.Timedelta(minutes=bar_minutes)

        # A session return is known at its end boundary. Keep it keyed by the
        # calendar date on which the session starts, then read yesterday's
        # value at the next reversal-session start.
        session_returns: dict[pd.Timestamp, float] = {}
        for day in pd.DatetimeIndex(timestamps.normalize().unique()):
            start = day + pd.Timedelta(hours=reversal_start_hour)
            expected = pd.date_range(
                start, periods=duration_minutes // bar_minutes, freq=bar_delta
            )
            if not all(stamp in index_set for stamp in expected):
                continue
            session_opens = opens.reindex(expected).to_numpy()
            session_closes = closes.reindex(expected).to_numpy()
            session_open = session_opens[0]
            session_close = session_closes[-1]
            if (
                np.isfinite(session_opens).all()
                and np.isfinite(session_closes).all()
                and session_open > 0
            ):
                session_returns[day] = session_close / session_open - 1.0

        result = pd.DataFrame(0.0, index=df.index, columns=OUTPUT_COLUMNS)
        if len(result):
            result.iloc[0] = np.nan
        close_times = timestamps + bar_delta
        for i, close_time in enumerate(close_times):
            if i == 0:
                continue
            previous_close = close_times[i - 1]
            crossed = []
            for boundary_hour in (reversal_start_hour, reversal_end_hour):
                boundary = close_time.normalize() + pd.Timedelta(hours=boundary_hour)
                if boundary > close_time:
                    boundary -= pd.Timedelta(days=1)
                if previous_close < boundary <= close_time:
                    crossed.append((boundary_hour, boundary))

            if not crossed:
                continue
            if len(crossed) > 1:
                result.iloc[i, result.columns.get_loc("utc_session_exit_long")] = 1.0
                result.iloc[i, result.columns.get_loc("utc_session_exit_short")] = 1.0
                continue

            hour, boundary = crossed[0]
            if hour == reversal_start_hour:
                prior_return = session_returns.get(
                    boundary.normalize() - pd.Timedelta(days=1)
                )
                if prior_return is not None and prior_return < 0:
                    result.iloc[i, result.columns.get_loc("utc_session_long")] = 1.0
                    result.iloc[i, result.columns.get_loc("utc_session_exit_short")] = (
                        1.0
                    )
                elif prior_return is not None and prior_return > 0:
                    result.iloc[i, result.columns.get_loc("utc_session_short")] = 1.0
                    result.iloc[i, result.columns.get_loc("utc_session_exit_long")] = (
                        1.0
                    )
                else:
                    result.iloc[i, result.columns.get_loc("utc_session_exit_long")] = (
                        1.0
                    )
                    result.iloc[i, result.columns.get_loc("utc_session_exit_short")] = (
                        1.0
                    )
            elif hour == reversal_end_hour:
                result.iloc[i, result.columns.get_loc("utc_session_long")] = 1.0
                result.iloc[i, result.columns.get_loc("utc_session_exit_short")] = 1.0

        return pd.concat([df, result], axis=1)

    @classmethod
    def get_default_params(cls) -> dict[str, int]:
        return {
            "reversal_start_hour": 0,
            "reversal_end_hour": 12,
            "bar_minutes": 60,
        }

    def get_feature_columns(self, params: dict[str, Any] | None = None) -> list[str]:
        return list(OUTPUT_COLUMNS)

    def get_signal_columns(self, params: dict[str, Any] | None = None) -> list[str]:
        return list(OUTPUT_COLUMNS)

    @classmethod
    def get_param_schema(cls) -> dict[str, dict[str, str | int]]:
        return {
            "reversal_start_hour": {"type": "int", "default": 0, "min": 0, "max": 23},
            "reversal_end_hour": {"type": "int", "default": 12, "min": 0, "max": 23},
            "bar_minutes": {"type": "int", "default": 60, "min": 1, "max": 1440},
        }


__all__ = ["OUTPUT_COLUMNS", "UTCSessionReversalIndicator"]
