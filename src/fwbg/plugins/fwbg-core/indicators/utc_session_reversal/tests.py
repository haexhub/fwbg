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
    # 5-to-17 UTC return on 1 January is positive, so the 2 January daytime
    # position must be short. The following day's daytime return is negative,
    # so the 3 January daytime position must be long.
    frame.loc["2024-01-01 16:00", "C"] = 110.0
    frame.loc["2024-01-02 16:00", "C"] = 90.0
    return frame


def test_boundary_flags_follow_only_completed_prior_session():
    result = Indicator().compute(hourly())

    # Bar 04:00 closes at 05:00 UTC, the daytime session boundary.
    assert result.loc["2024-01-02 04:00", "utc_session_short"] == 1.0
    assert result.loc["2024-01-02 04:00", "utc_session_exit_long"] == 1.0
    # Bar 16:00 closes at 17:00 UTC; the complementary session is long.
    assert result.loc["2024-01-02 16:00", "utc_session_long"] == 1.0
    assert result.loc["2024-01-02 16:00", "utc_session_exit_short"] == 1.0
    # The next daytime rule reverses the negative 2 January session.
    assert result.loc["2024-01-03 04:00", "utc_session_long"] == 1.0
    assert result.loc["2024-01-03 04:00", "utc_session_exit_short"] == 1.0


def test_missing_prior_session_exits_to_cash_without_fabricating_a_signal():
    frame = hourly().drop(pd.Timestamp("2024-01-01 08:00"))
    result = Indicator().compute(frame)

    boundary = result.loc["2024-01-02 04:00"]
    assert boundary["utc_session_long"] == 0.0
    assert boundary["utc_session_short"] == 0.0
    assert boundary["utc_session_exit_long"] == 1.0
    assert boundary["utc_session_exit_short"] == 1.0


def test_zero_prior_session_return_exits_both_sides_without_entry():
    frame = hourly()
    frame.loc["2024-01-01 16:00", "C"] = 100.0
    result = Indicator().compute(frame)

    boundary = result.loc["2024-01-02 04:00"]
    assert boundary["utc_session_long"] == 0.0
    assert boundary["utc_session_short"] == 0.0
    assert boundary["utc_session_exit_long"] == 1.0
    assert boundary["utc_session_exit_short"] == 1.0


def test_missing_boundary_bar_emits_transition_at_first_available_close():
    frame = hourly().drop(pd.Timestamp("2024-01-02 16:00"))
    result = Indicator().compute(frame)

    # The 17:00 boundary bar is absent. Bar 17:00–18:00 is the first
    # available close after the boundary, so it emits the delayed transition.
    boundary = result.loc["2024-01-02 17:00"]
    assert boundary["utc_session_long"] == 1.0
    assert boundary["utc_session_exit_short"] == 1.0


def test_gap_across_multiple_boundaries_exits_both_sides_without_entry():
    frame = hourly().drop(
        pd.date_range("2024-01-01 16:00", "2024-01-02 04:00", freq="h")
    )
    result = Indicator().compute(frame)

    # This gap crosses both 17:00 and the next 05:00 boundary. The indicator
    # cannot know which intermediate position transitions were executable.
    boundary = result.loc["2024-01-02 05:00"]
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
    ],
)
def test_invalid_session_definitions_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Indicator().compute(hourly(), **kwargs)
