"""Phase filter: causal features, honest walk-forward, planted and absent signals."""

import numpy as np
import pandas as pd
import pytest

from fwbg.exploration import phase_filter
from fwbg.exploration.phase_filter import (
    PhaseFilterStudy,
    analyze_phase_filter,
    market_frame,
    walk_forward,
)

STUDY = PhaseFilterStudy(split="2015-01-01", windows=(36,), tests=2)


def market(seed, planted=False, n=12000):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2010-01-01", periods=n, freq="4h")
    size = np.where(planted & (index.day <= 4), 4.0, 1.0)
    close = 20000 + np.cumsum(rng.standard_normal(n) * size)
    frame = pd.DataFrame({"O": np.r_[20000, close[:-1]], "C": close}, index=index)
    frame["H"] = frame.max(axis=1) + rng.random(n)
    frame["L"] = frame[["O", "C"]].min(axis=1) - rng.random(n)
    return frame[list("OHLC")]


def test_later_bars_never_change_the_features():
    prices = market(1, n=1500)
    changed = prices.copy()
    changed.iloc[1000:] *= 2
    before, after = (
        market_frame(p, PhaseFilterStudy(split="2015-01-01"), 24)
        .drop(columns=["excursion", "end"])
        .iloc[:1000]
        for p in (prices, changed)
    )
    pd.testing.assert_frame_equal(before, after)
    assert before["phase_length"].gt(0).any()


@pytest.mark.parametrize("planted", [False, True])
def test_only_a_planted_calendar_effect_is_found(planted):
    markets = {f"S{i}": market(i, planted) for i in range(4)}
    result = analyze_phase_filter(markets, STUDY, 12)
    tests = result["tests"]
    assert tests["filter finds phases before large moves"] is planted
    assert tests["phase adds to volatility"] is planted
    if planted:
        shuffled = result["hit_rate_with_group_shuffled"]
        assert min(shuffled, key=shuffled.get) == "calendar"


def test_a_year_is_judged_without_its_own_outcomes(monkeypatch):
    rows = phase_filter._all_rows({"A": market(1), "B": market(2)}, STUDY, 12)
    calls, _ = walk_forward(rows, STUDY)
    altered = rows.copy()
    altered.loc[altered["time"].dt.year == 2014, "excursion"] *= 100
    again, _ = walk_forward(altered, STUDY)
    first = calls["time"].dt.year == 2014
    assert first.any()
    pd.testing.assert_series_equal(calls["full"][first], again["full"][first])
    assert not calls["hit"][first].equals(again["hit"][first])


def test_calls_are_spaced_in_bars_not_in_rows():
    calls = pd.DataFrame(
        {
            "symbol": "A",
            "time": pd.to_datetime(["2015-03-01", "2015-03-02", "2015-06-01"]),
            "bar": [100, 101, 600],
            "phase_length": 30,
            "hit": True,
            "full": True,
        }
    )
    times = [c["time"][:10] for c in phase_filter._call_list(calls, 48)]
    assert times == ["2015-03-01", "2015-06-01"]


def test_a_year_with_only_new_markets_is_skipped():
    markets = {"A": market(1, n=8760), "B": market(2)}
    markets["B"].index = markets["B"].index + pd.DateOffset(years=4)
    rows = phase_filter._all_rows(markets, STUDY, 12)
    calls, _ = walk_forward(rows, STUDY)
    assert len(calls)


def test_no_calls_and_no_hits_give_no_numbers():
    calls = pd.DataFrame(
        {
            "time": pd.to_datetime(["2015-01-01", "2015-04-01"]),
            "hit": [False, False],
            "full": [False, False],
            "volatility": [False, False],
        }
    )
    intervals = phase_filter._intervals(calls, 1)
    assert intervals["full"] == [None, None]
    assert phase_filter._hit_rate(calls, "full") is None


def test_a_model_without_calls_has_no_interval():
    calls = pd.DataFrame(
        {
            "time": pd.to_datetime(["2015-01-01", "2015-04-01"]),
            "hit": [True, False],
            "full": [True, False],
            "volatility": [False, False],
        }
    )
    intervals = phase_filter._intervals(calls, 1)
    assert intervals["volatility"] == intervals["gain"] == [None, None]
    assert intervals["full"][0] is not None


def test_a_single_market_has_no_others_and_still_runs():
    rows = phase_filter._all_rows({"A": market(1)}, STUDY, 12)
    assert rows["others_active"].isna().all()
    calls, _ = walk_forward(rows, STUDY)
    assert len(calls)
