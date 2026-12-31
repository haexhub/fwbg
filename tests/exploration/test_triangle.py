"""Triangles: a drawn one, the confirmation rules, causality and planted trades."""

import numpy as np
import pandas as pd
import pytest

from fwbg.exploration import first_touch, triangle
from fwbg.exploration.triangle import (
    FAILED,
    STEEP,
    TIGHT,
    TriangleStudy,
    analyze_triangles,
    side_stability,
    triangle_breaks,
    triangle_trades,
)

STUDY = TriangleStudy(split="2024-06-01")
# Turning points: bar, price. The upper side runs 120, 116, 112, the lower one
# 100, 104, 107, so the triangle that starts at bar 30 is 20 high.
TURNS = [(0, 110), (30, 120), (34, 100), (40, 116), (46, 104), (50, 112), (52, 107)]


def bars(turns, extra=()):
    at, price = zip(*turns)
    close = np.r_[np.interp(np.arange(at[-1] + 1), at, price), list(extra)]
    index = pd.date_range("2024-01-01", periods=len(close), freq="h")
    return pd.DataFrame({"O": close, "H": close, "L": close, "C": close}, index=index)


@pytest.mark.parametrize("mirrored", [False, True])
def test_break_of_a_drawn_triangle(mirrored):
    prices = bars(TURNS, [109, 109, 115])
    if mirrored:
        prices = 220 - prices
    events = triangle_breaks(prices, STUDY)
    event = events.iloc[-1]
    assert event["bar"] == 55 and event["side"] == (-1 if mirrored else 1)
    assert event["start"] == 30
    assert event["confirmed"] <= 52
    # Height at the first bar: 120 against the lower side extended back.
    assert event["target_distance"] == pytest.approx(20 + 4 * 7 / 18, abs=1.5)
    # The last seven bars before the break turn at 107.
    assert event["stop"] == pytest.approx(220 - 107 if mirrored else 107)


def test_a_close_that_stays_inside_is_no_break():
    events = triangle_breaks(bars(TURNS, [109, 109, 109]), STUDY)
    assert not (events["bar"] > 52).any()


def test_a_strong_move_is_not_the_first_side():
    # The drawn triangle after a fall from 160: it still starts at bar 30.
    prices = bars([(0, 160), (20, 160), (26, 100), *TURNS[1:]], [109, 109, 115])
    assert triangle_breaks(prices, STUDY)["start"].iloc[-1] == 30
    # Without the later highs only the fall itself could be the upper side.
    # The best later high, 134, takes back 57 % of it.
    weak = [(0, 160), (20, 160), (26, 100), (32, 134), (38, 104), (44, 126), (48, 108)]
    prices = bars(weak, [110, 110, 135])
    loose = TriangleStudy(split="2024-06-01", min_return=0, min_bars=27)
    strict = TriangleStudy(split="2024-06-01", min_bars=27)
    assert (triangle_breaks(prices, loose)["start"] == 20).any()
    assert not (triangle_breaks(prices, strict)["start"] == 20).any()


def walk(seed, n=12000):
    rng = np.random.default_rng(seed)
    close = 5000 + np.cumsum(rng.standard_normal(n))
    frame = pd.DataFrame(
        {"O": np.r_[5000, close[:-1]], "C": close},
        index=pd.date_range("2010-01-01", periods=n, freq="4h"),
    )
    frame["H"] = frame.max(axis=1) + rng.random(n)
    frame["L"] = frame[["O", "C"]].min(axis=1) - rng.random(n)
    return frame


def test_every_break_follows_two_closes_inside_the_fixed_triangle():
    events = triangle_breaks(walk(3), STUDY)
    assert len(events) > 20
    assert (events["bar"] - events["confirmed"] > STUDY.inside_bars).all()


def test_later_bars_never_change_a_break():
    prices = walk(1, 3000)
    changed = prices.copy()
    changed.iloc[2000:] *= 2
    before, after = (triangle_breaks(p, STUDY) for p in (prices, changed))
    before, after = (e[e["bar"] < 2000] for e in (before, after))
    assert len(before) > 3
    pd.testing.assert_frame_equal(before, after)


@pytest.mark.parametrize("after,first", [(140, "target"), (90, "stop")])
def test_first_touch_of_target_or_stop(after, first):
    # A flat start gives the study its volatility scale.
    turns = [(0, 110)] + [(at + 200, price) for at, price in TURNS]
    prices = bars(turns, [109, 109, 115, 115] + [after] * 80)
    trade = triangle_trades(prices, STUDY, 40).iloc[-1]
    assert trade[f"break_{first}"]
    assert trade["break_target"] != trade["break_stop"]
    assert trade["reverse_target"] == (first == "stop")


def test_no_break_is_taken_while_a_trade_is_open(monkeypatch):
    prices, study = walk(2), TriangleStudy(split="2013-01-01")
    unresolved = (0.0, -1, 0.0, -1)
    monkeypatch.setattr(first_touch, "_simulate_trade_numba", lambda *_: unresolved)
    trades = triangle_trades(prices, study, 200)
    assert len(trades) > 5
    assert (np.diff(prices.index.get_indexer(trades.index)) >= 200).all()


def test_the_opposite_break_after_a_failed_break():
    # Up at bar 55, back inside, then below the lower side as it was at bar 55.
    prices = bars(TURNS, [109, 109, 115, 112, 108, 101, 99])
    events = triangle_breaks(prices, STUDY)
    failed = events[events["failed"]].iloc[-1]
    assert failed["bar"] == 58 and failed["side"] == -1
    assert failed["tight_stop"] == 101
    never_back = bars(TURNS, [109, 109, 115, 116, 117, 118, 119])
    assert not triangle_breaks(never_back, STUDY)["failed"].any()


def test_a_tight_stop_keeps_a_minimum_distance():
    prices, study = walk(4), TriangleStudy(split="2013-01-01")
    wide = triangle_trades(prices, study, 72)["even_rate"].mean()
    tight = triangle_trades(prices, study, 72, tight=True)["even_rate"]
    assert tight.mean() < wide
    assert tight.min() > 0


def test_stability_reports_angles_and_both_outcomes():
    sides = side_stability(walk(5), TriangleStudy(split="2013-01-01"))
    assert len(sides) > 50
    assert sides["degrees"].between(0, 90).all()
    assert 0 < sides["holds"].mean() < 1


@pytest.mark.parametrize("planted", [None, False, True])
def test_only_a_planted_follow_through_is_found(planted):
    """Planted after no break, after first breaks or after failed ones."""
    study = TriangleStudy(split="2013-01-01", tests=3)
    markets = {}
    for seed in range(8):
        prices = walk(seed)
        if planted is not None:
            events = triangle_breaks(prices, study)
            push = np.zeros(len(prices))
            for event in events[events["failed"] == planted].itertuples():
                push[event.bar + 1 : event.bar + 31] = event.side * 0.6
            prices = prices.add(np.cumsum(push), axis=0)
        markets[f"S{seed}"] = prices
    tests = analyze_triangles(markets, study, 72)["tests"]
    assert not tests[STEEP]["passes"]
    assert tests[TIGHT]["passes"] is (planted is False)
    assert tests[FAILED]["passes"] is (planted is True)


def test_a_gap_beyond_the_tight_stop_is_not_traded(monkeypatch):
    prices, study = walk(2), TriangleStudy(split="2013-01-01")
    real = triangle_breaks(prices, study)

    def gapped(*_):
        events = real[~real["failed"]].copy()
        # A stop on the far side of the next open.
        opens = prices["O"].to_numpy()[events["bar"] + 1]
        events["tight_stop"] = opens + events["side"] * 5
        return events

    monkeypatch.setattr(triangle, "triangle_breaks", gapped)
    assert len(real) and triangle_trades(prices, study, 72, tight=True).empty
