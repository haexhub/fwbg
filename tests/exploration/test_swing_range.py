"""Wide ranges: hand-made swings, failed breaks and a planted reversal."""

import numpy as np
import pandas as pd
import pytest

from fwbg.exploration.quiet import spaced
from fwbg.exploration.swing_range import (
    FAILED,
    _changes,
    SwingRangeStudy,
    analyze_swing_ranges,
    range_frame,
)

SMALL = SwingRangeStudy(
    split="2024-02-01", window=8, return_bars=2, min_swings=3, max_drift=0.5
)
# Closes swing 101, 109, 101, 109 inside a range of 100 to 110.
SWINGS = [101, 105, 109, 105, 101, 105, 109, 105, 101, 105, 109, 105]

# Bars on both sides of the split.
SWINGS_LONG = [(c, c + 1, c - 1, c) for c in SWINGS] * 100


def bars(extra):
    rows = [(c, c + 1, c - 1, c) for c in SWINGS] + extra
    index = pd.date_range("2024-01-01", periods=len(rows), freq="h")
    return pd.DataFrame(rows, columns=list("OHLC"), index=index, dtype=float)


def last(extra):
    return range_frame(bars(extra), SMALL, 1).iloc[-1]


def test_swings_between_the_edges_make_a_range():
    row = range_frame(bars([]), SMALL, 1).iloc[-1]
    assert row["swings"] == 3 and row["range"]
    trend = pd.DataFrame(
        {c: np.arange(100.0, 130) + d for c, d in zip("OHLC", (0, 1, -1, 0))},
        index=pd.date_range("2024-01-01", periods=30, freq="h"),
    )
    assert not range_frame(trend, SMALL, 1)["range"].any()


@pytest.mark.parametrize(
    "extra,broken,failed",
    [
        ([(105, 112, 104, 111)], 1, 0),  # close outside
        ([(105, 112, 104, 108)], 0, 1),  # wick outside, close inside
        ([(105, 106, 98, 102)], 0, -1),
        ([(105, 112, 98, 105)], 0, 0),  # both edges
        ([(105, 109, 104, 108)], 0, 0),  # never outside
    ],
)
def test_break_and_failed_break(extra, broken, failed):
    row = last(extra)
    assert (row["broken"], row["failed"]) == (broken, failed)


def test_break_fails_only_when_the_close_returns_in_time():
    outside = (111, 112, 110.5, 111)
    assert last([outside, (111, 111, 104, 105)])["failed"] == 1
    assert last([outside, outside, (111, 111, 104, 105)])["failed"] == 0


def test_later_bars_never_change_the_inputs():
    rng = np.random.default_rng(1)
    close = 1000 + np.cumsum(rng.standard_normal(900))
    prices = pd.DataFrame(
        {"O": close, "H": close + 1, "L": close - 1, "C": close},
        index=pd.date_range("2020-01-01", periods=900, freq="4h"),
    )
    changed = prices.copy()
    changed.iloc[600:] *= 2
    study = SwingRangeStudy(split="2020-03-01")
    inputs = ["scale", "swings", "range", "broken", "failed"]
    before, after = (range_frame(p, study, 24)[inputs][:600] for p in (prices, changed))
    pd.testing.assert_frame_equal(before, after)
    assert before["failed"].ne(0).any()


@pytest.mark.parametrize("planted", [False, True])
def test_only_a_planted_reversal_is_found(planted):
    study = SwingRangeStudy(split="2013-01-01", tests=6)
    markets = {}
    for seed in range(6):
        rng = np.random.default_rng(seed)
        close = 5000 + np.cumsum(rng.standard_normal(12000))
        prices = pd.DataFrame(
            {"O": np.r_[5000, close[:-1]], "C": close},
            index=pd.date_range("2010-01-01", periods=12000, freq="4h"),
        )
        prices["H"] = prices.max(axis=1) + rng.random(12000)
        prices["L"] = prices[["O", "C"]].min(axis=1) - rng.random(12000)
        if planted:
            failed = range_frame(prices, study, 24)["failed"].to_numpy()
            push = np.zeros(12000)
            # Far enough apart that one planted move does not erase the next event.
            for i in spaced(failed != 0, 48):
                push[i + 1 : i + 25] -= failed[i] * 0.25
            prices = prices.add(np.cumsum(push), axis=0)
        markets[f"S{seed}"] = prices
    result = analyze_swing_ranges(markets, study, 24)
    assert result["tests"][FAILED]["passes"] is planted


def test_changes_ignore_bars_between_the_zones():
    zones = np.array([[0, 1, 0, -1, -1, 0, 1], [0, 0, 1, 0, 0, 1, 0], [0] * 7])
    assert _changes(zones).tolist() == [2, 0, 0]


def test_a_market_without_discovery_bars_stays_out_of_the_large_move_test():
    early = bars(SWINGS_LONG)
    late = early.set_axis(early.index + pd.DateOffset(years=5))
    alone = analyze_swing_ranges({"A": early}, SMALL, 2)
    both = analyze_swing_ranges({"A": early, "B": late}, SMALL, 2)
    name = "large move after a range"
    assert both["groups"][name]["confirmation"] == alone["groups"][name]["confirmation"]
