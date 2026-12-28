"""Hand-calculated breakout paths, including the mirrored short case."""

import json

import pandas as pd
import pytest

from fwbg.exploration.events import EventStudy
from fwbg.exploration.exit_analyzer import analyze_asset, format_terminal_output


@pytest.mark.parametrize("direction", ["long", "short"])
@pytest.mark.parametrize(
    "close,group", [(102, "breakout"), (101, "near"), (100.5, "near")]
)
def test_event_path(tmp_path, direction, close, group):
    # Constant true range of 2 through the decision. Entry 104, stop 102,
    # target 108, stop first, later recovery. Decision close is not the fill.
    rows = [(100, 101, 99, 100)] * 13 + [
        (101, 102, 100, close),
        (104, 105, 101, 103),
        (103, 109, 102, 106),
    ]
    if direction == "short":
        rows = [(200 - o, 200 - low, 200 - h, 200 - c) for o, h, low, c in rows]
    path = tmp_path / "TEST_HOUR_1.csv"
    frame = pd.DataFrame(rows, columns=list("OHLC"))
    frame.insert(0, "T", pd.date_range("2024-01-01", periods=len(rows), freq="h"))
    frame.to_csv(path, index=False)
    result = analyze_asset(str(path), max_bars=2, event_study=EventStudy(3, 0.25, 1, 2))
    stats = result["groups"][direction]
    assert stats["reference"]["count"] == 1
    assert stats[group] == dict(count=1, move=1, mfe=2.5, mae=1.5, excess=0)
    assert stats["near" if group == "breakout" else "breakout"]["move"] is None
    assert stats["stops"]["stopped"] == (group == "breakout")
    assert stats["stops"]["later_target"] == (group == "breakout")
    assert "overlap" in format_terminal_output(result)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("horizon,expected", [(1, 0), (2, 1)])
def test_stop_and_target_same_bar_do_not_prove_recovery(tmp_path, horizon, expected):
    path = tmp_path / "TEST_HOUR_1.csv"
    rows = [(100, 101, 99, 100)] * 13 + [
        (101, 102, 100, 102),
        (104, 109, 101, 102),
        (102, 103, 101, 102),
    ]
    frame = pd.DataFrame(rows, columns=list("OHLC"))
    frame.insert(0, "T", pd.date_range("2024-01-01", periods=len(rows), freq="h"))
    frame.to_csv(path, index=False)
    result = analyze_asset(
        str(path), max_bars=horizon, event_study=EventStudy(3, 0.25, 1, 2)
    )
    assert result["groups"]["long"]["stops"] == {
        "stopped": 1,
        "observable": expected,
        "later_entry": 0,
        "later_target": 0,
        "mean_stop_bar_overshoot_atr": 0.5,
    }


@pytest.mark.parametrize("direction", ["long", "short"])
def test_one_shot_reentry_waits_for_close_recovery_then_uses_shared_barrier_path(
    tmp_path, direction
):
    path = tmp_path / "TEST_HOUR_1.csv"
    rows = [(100, 101, 99, 100)] * 13 + [
        (101, 102, 100, 102),  # breakout decision
        (104, 105, 101, 103),  # next-open entry, then initial stop
        (103, 104, 102, 104),  # later close recovers the original entry
        (104, 108, 103, 107),  # next-open re-entry reaches its target
        (107, 108, 106, 107),
    ]
    if direction == "short":
        rows = [(200 - o, 200 - low, 200 - h, 200 - c) for o, h, low, c in rows]
    frame = pd.DataFrame(rows, columns=list("OHLC"))
    frame.insert(0, "T", pd.date_range("2024-01-01", periods=len(rows), freq="h"))
    frame.to_csv(path, index=False)

    result = analyze_asset(
        str(path),
        max_bars=4,
        event_study=EventStudy(3, 0.25, 1, 1.5, reentry_after_stop=True),
    )

    assert result["groups"][direction]["reentry"] == {
        "initial_stops": 1,
        "reentry_signals": 1,
        "target": 1,
        "second_stop": 0,
        "unresolved": 0,
        "target_rate": 1.0,
    }
    assert "One-shot post-stop re-entry" in format_terminal_output(result)


@pytest.mark.parametrize("horizon", [1, 100])
def test_unusable_windows_produce_no_estimates(tmp_path, horizon):
    path = tmp_path / "TEST_HOUR_1.csv"
    frame = pd.DataFrame(100, columns=list("OHLC"), index=range(16))
    frame.insert(0, "T", pd.date_range("2024-01-01", periods=len(frame), freq="h"))
    frame.to_csv(path, index=False)
    result = analyze_asset(str(path), max_bars=horizon, event_study=EventStudy(3))
    assert result["groups"]["short"]["reference"]["count"] == 0
    assert result["groups"]["long"]["breakout"]["excess"] is None


@pytest.mark.parametrize("bad_high", [float("nan"), 98])
def test_bad_event_prices_fail_closed(tmp_path, bad_high):
    frame = pd.DataFrame(100.0, columns=list("OHLC"), index=range(16))
    frame.loc[14, "H"] = bad_high
    frame.insert(0, "T", pd.date_range("2024-01-01", periods=len(frame), freq="h"))
    path = tmp_path / "TEST_HOUR_1.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="finite OHLC|bar range"):
        analyze_asset(str(path), max_bars=1, event_study=EventStudy(3))


@pytest.mark.parametrize("columns", ["C", "OHL", "OHLV"])
def test_event_requires_observed_ohlc(tmp_path, columns):
    from fwbg.data.loader import load_data_aligned

    path = tmp_path / "TEST_HOUR_1.csv"
    frame = pd.DataFrame(100.0, columns=list(columns), index=range(18))
    frame.insert(0, "T", pd.date_range("2024-01-01", periods=len(frame), freq="h"))
    frame.to_csv(path, index=False)
    if columns == "C":
        assert load_data_aligned(str(path))["O"].eq(100).all()
    with pytest.raises(ValueError, match="OHLC"):
        analyze_asset(str(path), max_bars=2, event_study=EventStudy(3))


@pytest.mark.parametrize("price", ["0", "invalid"])
def test_cutoff_prices_do_not_affect_events(tmp_path, price):
    path = tmp_path / "TEST_HOUR_1.csv"
    frame = pd.DataFrame([(100, 101, 99, 100)] * 24, columns=list("OHLC"))
    frame.insert(0, "T", pd.date_range("2024-01-01", periods=len(frame), freq="h"))
    frame.to_csv(path, index=False)
    options = dict(max_bars=2, event_study=EventStudy(3), end_date="2024-01-02")
    expected = analyze_asset(str(path), **options)
    with path.open("a") as out:
        out.write(f"2024-01-02 00:00:00,100,101,{price},100\n")
    assert analyze_asset(str(path), **options) == expected
    with pytest.raises(ValueError):
        analyze_asset(str(path), max_bars=2, event_study=EventStudy(3))


@pytest.mark.parametrize("direction", ["long", "short"])
@pytest.mark.parametrize("close,expected", [(100.8, 1), (100.79999, 0)])
def test_decimal_near_boundary(tmp_path, direction, close, expected):
    path = tmp_path / "TEST_HOUR_1.csv"
    rows = [(100, 101, 99, 100)] * 13 + [(101, 102, 100, close), (103, 104, 102, 103)]
    if direction == "short":
        rows = [(200 - o, 200 - low, 200 - h, 200 - c) for o, h, low, c in rows]
    frame = pd.DataFrame(rows, columns=list("OHLC"))
    frame.insert(0, "T", pd.date_range("2024-01-01", periods=len(frame), freq="h"))
    frame.to_csv(path, index=False)
    result = analyze_asset(str(path), max_bars=1, event_study=EventStudy(3))
    assert result["groups"][direction]["near"]["count"] == expected


@pytest.mark.parametrize("factor", [1, 1000])
def test_windowed_epoch_timestamps(tmp_path, factor):
    path = tmp_path / "TEST_HOUR_1.csv"
    frame = pd.DataFrame([(100, 101, 99, 100)] * 27, columns=list("OHLC"))
    frame.insert(
        0, "T", [(1704067200 + index * 3600) * factor for index in frame.index]
    )
    frame.to_csv(path, index=False)
    report = analyze_asset(
        str(path), max_bars=2, event_study=EventStudy(3), end_date="2024-01-02"
    )
    assert report["groups"]["long"]["reference"]["count"] == 9


@pytest.mark.parametrize("factor", [1, 1000])
def test_headerless_epoch_preserves_first_bar(tmp_path, factor):
    from fwbg.data.loader import load_data_aligned

    path = tmp_path / "TEST_HOUR_1.csv"
    path.write_text(
        f"{1704067200 * factor},100,101,99,100,5\n{1704070800 * factor},101,102,100,101,6\n"
    )
    for strict in (False, True):
        bars = load_data_aligned(str(path), require_ohlc=strict)
        assert bars.index.tolist() == list(
            pd.date_range("2024-01-01", periods=2, freq="h")
        )


def test_windowed_close_only_still_loads(tmp_path):
    from fwbg.data.loader import load_data_aligned

    path = tmp_path / "TEST_HOUR_1.csv"
    path.write_text("Time,Close\n2024-01-01,100\n2024-01-02,101\n")
    bars = load_data_aligned(str(path), end_date="2024-01-02")
    assert bars["C"].tolist() == [100]
    with pytest.raises(ValueError, match="observed OHLC"):
        load_data_aligned(str(path), end_date="2024-01-02", require_ohlc=True)
