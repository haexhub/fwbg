"""Hand-calculated alignment cases for descriptive signal events."""

import pandas as pd
import pytest

from fwbg.exploration.signal_events import analyze_signal_events, load_signal_events


def _bars(times, opens, closes):
    frame = pd.DataFrame(
        {
            "O": opens,
            "H": [max(o, c) + 1 for o, c in zip(opens, closes)],
            "L": [min(o, c) - 1 for o, c in zip(opens, closes)],
            "C": closes,
        },
        index=pd.DatetimeIndex(times),
    )
    return frame


def _events(rows):
    frame = pd.DataFrame(rows, columns=["event_id", "direction"])
    frame.index = pd.DatetimeIndex([row[0] for row in rows])
    return frame


def test_first_eligible_bar_and_direction_adjusted_horizon():
    bars = _bars(
        pd.date_range("2024-01-02 14:00", periods=4, freq="15min"),
        [100, 101, 103, 105],
        [101, 103, 105, 104],
    )
    events = _events(
        [
            (pd.Timestamp("2024-01-02 14:07"), "long"),
            (pd.Timestamp("2024-01-02 14:30"), "short"),
        ]
    )
    result = analyze_signal_events(bars, events, horizon=2)

    long, short = result["events"]
    assert long["start_bar_timestamp_utc"] == "2024-01-02T14:15:00"
    assert long["end_close"] == 105
    assert long["direction_adjusted_change"] == 4
    assert long["direction_adjusted_return_pct"] == pytest.approx(100 * 4 / 101)
    assert short["start_bar_timestamp_utc"] == "2024-01-02T14:30:00"
    assert short["direction_adjusted_change"] == -1
    assert short["direction_adjusted_return_pct"] == pytest.approx(-100 / 103)
    assert result["summaries"]["long"]["count"] == 1
    assert result["summaries"]["long"]["mean_return_pct"] == pytest.approx(
        100 * 4 / 101
    )


def test_nanosecond_signal_after_coarse_bar_open_advances_to_next_bar():
    bars = _bars(
        pd.date_range("2024-01-02 10:00", periods=2, freq="h"),
        [100, 103],
        [102, 105],
    )
    bars.index = bars.index.as_unit("us")
    events = _events([(pd.Timestamp("2024-01-02T10:00:00.000000001"), "long")])

    result = analyze_signal_events(bars, events, horizon=1)

    assert result["events"][0]["start_bar_timestamp_utc"] == "2024-01-02T11:00:00"


def test_neutral_reference_keeps_raw_change_out_of_directional_measure():
    bars = _bars(
        pd.date_range("2024-01-02", periods=2, freq="h"), [100, 103], [102, 105]
    )
    events = _events([(pd.Timestamp("2024-01-02"), "neutral")])
    result = analyze_signal_events(bars, events, horizon=2)

    assert result["events"][0]["raw_price_change"] == 5
    assert result["events"][0]["direction_adjusted_change"] is None
    assert result["summaries"]["neutral"]["mean"] == 5
    assert "group_summaries" not in result


def test_group_summaries_compare_event_and_reference_populations():
    bars = _bars(
        pd.date_range("2024-01-02", periods=4, freq="h"),
        [100, 103, 105, 107],
        [102, 105, 109, 110],
    )
    events = pd.DataFrame(
        {
            "event_id": ["monday", "control"],
            "direction": ["long", "long"],
            "group": ["monday_down", "other_down"],
        },
        index=pd.DatetimeIndex(
            [pd.Timestamp("2024-01-02 00:00"), pd.Timestamp("2024-01-02 02:00")]
        ),
    )
    result = analyze_signal_events(bars, events, horizon=1)

    monday = result["group_summaries"]["monday_down"]["long"]
    assert monday["count"] == 1
    assert monday["mean"] == 2.0
    assert monday["std"] is None
    assert monday["mean_return_pct"] == pytest.approx(2.0)
    assert monday["median_return_pct"] == pytest.approx(2.0)
    assert result["group_summaries"]["other_down"]["long"]["mean"] == 4.0
    assert result["group_summaries"]["other_down"]["long"][
        "mean_return_pct"
    ] == pytest.approx(100 * 4 / 105)


def test_sign_permutation_preserves_direction_counts_and_is_reproducible():
    bars = _bars(
        pd.date_range("2024-01-02", periods=4, freq="h"),
        [100, 103, 105, 109],
        [103, 105, 109, 110],
    )
    events = _events(
        [
            (pd.Timestamp("2024-01-02 00:00"), "long"),
            (pd.Timestamp("2024-01-02 01:00"), "short"),
        ]
    )
    first = analyze_signal_events(
        bars, events, horizon=1, sign_permutations=1000, permutation_seed=17
    )["sign_permutation"]
    second = analyze_signal_events(
        bars, events, horizon=1, sign_permutations=1000, permutation_seed=17
    )["sign_permutation"]

    assert first == second
    assert first["count"] == 2
    assert first["long_count"] == first["short_count"] == 1
    assert first["observed_mean"] == 0.5
    assert "labels are exchangeable" in first["exchangeability_assumption"]
    assert 0.45 < first["upper_tail_p_value"] < 0.55


def test_sign_permutation_accepts_seed_above_32_bits():
    bars = _bars(
        pd.date_range("2024-01-02", periods=2, freq="h"),
        [100, 103],
        [103, 105],
    )
    events = _events(
        [
            (pd.Timestamp("2024-01-02 00:00"), "long"),
            (pd.Timestamp("2024-01-02 01:00"), "short"),
        ]
    )
    result = analyze_signal_events(
        bars, events, horizon=1, sign_permutations=100, permutation_seed=2**40
    )

    assert result["sign_permutation"]["seed"] == 2**40
    assert result["sign_permutation"]["status"] == "ok"


def test_cutoff_and_incomplete_windows_are_counted():
    bars = _bars(
        pd.date_range("2024-01-02", periods=3, freq="h"),
        [100, 101, 102],
        [101, 102, 103],
    )
    events = _events(
        [
            (pd.Timestamp("2024-01-02 01:00"), "long"),
            (pd.Timestamp("2024-01-02 02:00"), "long"),
            (pd.Timestamp("2024-01-03"), "long"),
        ]
    )
    result = analyze_signal_events(bars, events, horizon=2, end_date="2024-01-03")

    assert result["event_count"] == 2
    assert result["included_count"] == 1
    assert result["excluded"] == {"no_eligible_bar": 0, "incomplete_horizon": 1}


@pytest.mark.parametrize(
    "content,timezone,error",
    [
        ("timestamp,direction\n2024-01-01,long\n", None, "full date and time"),
        (
            "timestamp,direction,direction\n2024-01-01T10:00:00Z,long,short\n",
            None,
            "duplicate column",
        ),
        ("timestamp,direction\n10:30,long\n", "UTC", "full date and time"),
        (
            "timestamp,direction\n2024-01-01T10:00:00+01:60,long\n",
            None,
            "full date and time",
        ),
        (
            "timestamp,direction\n2024-01-01T10:00:00.0000000001Z,long\n",
            None,
            "full date and time",
        ),
        (
            "timestamp,direction\n2024-01-01T00:00:00Z,long\n2024-01-01T00:00:00Z,short\n",
            None,
            "unique",
        ),
        ("timestamp,direction\n2024-01-01T00:00:00Z,up\n", None, "unsupported"),
        (
            "timestamp,direction\n2024-01-02T00:00:00Z,long\n2024-01-01T00:00:00Z,short\n",
            None,
            "increasing",
        ),
    ],
)
def test_signal_input_validation(tmp_path, content, timezone, error):
    path = tmp_path / "events.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        load_signal_events(str(path), timezone=timezone)


def test_signal_group_is_loaded_and_must_not_be_empty(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text(
        "timestamp,direction,group\n2024-01-02T00:00:00Z,long,event\n",
        encoding="utf-8",
    )
    events = load_signal_events(str(path))
    assert events["group"].tolist() == ["event"]

    path.write_text(
        "timestamp,direction,group\n2024-01-02T00:00:00Z,long, \n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="empty signal group"):
        load_signal_events(str(path))


def test_naive_signal_timestamps_use_explicit_timezone(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text("timestamp,direction\n2024-01-02 09:00,long\n", encoding="utf-8")
    events = load_signal_events(str(path), timezone="America/New_York")
    assert events.index[0] == pd.Timestamp("2024-01-02 14:00")


def test_cutoff_stops_signal_reader_before_later_rows(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text(
        "timestamp,direction,event_id\n"
        "2024-01-01T00:00:00Z,long,before\n"
        "2024-01-02T00:00:00Z,invalid,at-cutoff\n"
        "not-a-timestamp,invalid,after-cutoff\n",
        encoding="utf-8",
    )
    events = load_signal_events(str(path), end_date="2024-01-02")
    assert events["event_id"].tolist() == ["before"]


def test_signal_reader_excludes_events_before_registered_window_start(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text(
        "timestamp,direction,event_id\n"
        "2024-01-01T23:59:00Z,long,outside\n"
        "2024-01-02T00:00:00Z,short,at-start\n",
        encoding="utf-8",
    )
    events = load_signal_events(str(path), start_date="2024-01-02")
    assert events["event_id"].tolist() == ["at-start"]


def test_signal_order_is_checked_across_rows_before_window_start(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text(
        "timestamp,direction\n2024-01-02T00:00:00Z,long\n2024-01-01T00:00:00Z,short\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="increasing"):
        load_signal_events(str(path), start_date="2024-01-03")


def test_horizon_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        analyze_signal_events(_bars([], [], []), _events([]), horizon=0)
