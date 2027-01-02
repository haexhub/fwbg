"""Tests for the UTC session reversal indicator."""

import pandas as pd
import pytest
import numpy as np

from fwbg.plugins import import_plugin_module

mod = import_plugin_module("fwbg-core", "indicators", "utc_session_reversal")
Indicator = mod.UTCSessionReversalIndicator


def hourly() -> pd.DataFrame:
    index = pd.date_range("2024-01-01", "2024-01-04", freq="h", inclusive="left")
    frame = pd.DataFrame({"O": 100.0, "C": 100.0}, index=index)
    # The first session return on 1 January is positive, so the next
    # reversal-session position must be short. The following return is
    # negative, so the next position must be long.
    frame.loc["2024-01-01 11:00", "C"] = 110.0
    frame.loc["2024-01-02 11:00", "C"] = 90.0
    return frame


def test_boundary_flags_follow_only_completed_prior_session():
    result = Indicator().compute(hourly())

    # The prior return is evaluated at the first session boundary.
    assert result.loc["2024-01-01 23:00", "utc_session_short"] == 1.0
    assert result.loc["2024-01-01 23:00", "utc_session_exit_long"] == 1.0
    # The complementary session boundary emits its configured long signal.
    assert result.loc["2024-01-02 11:00", "utc_session_long"] == 1.0
    assert result.loc["2024-01-02 11:00", "utc_session_exit_short"] == 1.0
    # The next reversal boundary uses the negative return from 2 January.
    assert result.loc["2024-01-02 23:00", "utc_session_long"] == 1.0
    assert result.loc["2024-01-02 23:00", "utc_session_exit_short"] == 1.0


def test_first_row_at_session_boundary_remains_nan():
    frame = hourly().loc["2024-01-01 16:00":]
    result = Indicator().compute(frame, reversal_start_hour=5, reversal_end_hour=17)

    assert result.iloc[0][list(mod.OUTPUT_COLUMNS)].isna().all()


def test_non_hour_divisor_intervals_accept_aligned_timestamps():
    index = pd.date_range("2024-01-01", periods=32, freq="45min")
    frame = pd.DataFrame({"O": 100.0, "C": 100.0}, index=index)

    result = Indicator().compute(frame, bar_minutes=45)

    assert result.loc["2024-01-01 11:15", "utc_session_long"] == 1.0
    assert result.loc["2024-01-01 23:15", "utc_session_exit_long"] == 1.0
    assert result.loc["2024-01-01 23:15", "utc_session_exit_short"] == 1.0


def test_missing_prior_session_exits_to_cash_without_fabricating_a_signal():
    frame = hourly().drop(pd.Timestamp("2024-01-01 08:00"))
    result = Indicator().compute(frame)

    boundary = result.loc["2024-01-01 23:00"]
    assert boundary["utc_session_long"] == 0.0
    assert boundary["utc_session_short"] == 0.0
    assert boundary["utc_session_exit_long"] == 1.0
    assert boundary["utc_session_exit_short"] == 1.0


def test_zero_prior_session_return_exits_both_sides_without_entry():
    frame = hourly()
    frame.loc["2024-01-01 11:00", "C"] = 100.0
    result = Indicator().compute(frame)

    boundary = result.loc["2024-01-01 23:00"]
    assert boundary["utc_session_long"] == 0.0
    assert boundary["utc_session_short"] == 0.0
    assert boundary["utc_session_exit_long"] == 1.0
    assert boundary["utc_session_exit_short"] == 1.0


def test_missing_boundary_bar_emits_transition_at_first_available_close():
    frame = hourly().drop(pd.Timestamp("2024-01-02 11:00"))
    result = Indicator().compute(frame)

    # The boundary bar is absent. The next available close emits the delayed
    # transition after the completed boundary.
    boundary = result.loc["2024-01-02 12:00"]
    assert boundary["utc_session_long"] == 1.0
    assert boundary["utc_session_exit_short"] == 1.0


def test_gap_across_reversal_boundary_emits_delayed_direction():
    frame = hourly().drop(pd.Timestamp("2024-01-01 23:00"))
    result = Indicator().compute(frame)

    boundary = result.loc["2024-01-02 00:00"]
    assert boundary["utc_session_short"] == 1.0
    assert boundary["utc_session_exit_long"] == 1.0


def test_gap_across_multiple_boundaries_exits_both_sides_without_entry():
    frame = hourly().drop(
        pd.date_range("2024-01-01 11:00", "2024-01-01 23:00", freq="h")
    )
    result = Indicator().compute(frame)

    # This gap crosses both daily boundaries. The indicator
    # cannot know which intermediate position transitions were executable.
    boundary = result.loc["2024-01-02 00:00"]
    assert boundary["utc_session_long"] == 0.0
    assert boundary["utc_session_short"] == 0.0
    assert boundary["utc_session_exit_long"] == 1.0
    assert boundary["utc_session_exit_short"] == 1.0


def test_prefix_is_stable_and_aware_indexes_are_normalized_to_utc():
    frame = hourly()
    full = Indicator().compute(frame)
    prefix = Indicator().compute(frame.iloc[:29])
    pd.testing.assert_frame_equal(full.iloc[:29], prefix)

    aware = Indicator().compute(frame.tz_localize("UTC"))
    columns = list(mod.OUTPUT_COLUMNS)
    np.testing.assert_allclose(
        aware[columns].to_numpy(), full[columns].to_numpy(), equal_nan=True
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"reversal_start_hour": 24}, "between 0 and 23"),
        ({"reversal_start_hour": 5, "reversal_end_hour": 5}, "must differ"),
        ({"bar_minutes": 7}, "divide 1440"),
        (
            {
                "reversal_start_hour": 5,
                "reversal_end_hour": 17,
                "bar_minutes": 45,
            },
            "boundaries must align",
        ),
    ],
)
def test_invalid_session_definitions_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Indicator().compute(hourly(), **kwargs)


@pytest.mark.parametrize(
    "offset",
    [pd.Timedelta(seconds=30), pd.Timedelta(nanoseconds=1)],
)
def test_subminute_timestamp_offsets_are_rejected(offset):
    frame = hourly()
    frame.index = frame.index + offset

    with pytest.raises(ValueError, match="exact interval boundaries"):
        Indicator().compute(frame)
