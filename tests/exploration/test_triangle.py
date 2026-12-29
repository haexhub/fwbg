"""Triangles: a drawn one, near misses, causality and a planted follow-through."""

import numpy as np
import pandas as pd
import pytest

from fwbg.exploration.quiet import spaced
from fwbg.exploration.triangle import (
    CARRY,
    FOLLOW,
    TriangleStudy,
    analyze_triangles,
    triangle_frame,
)

STUDY = TriangleStudy(split="2024-06-01")
# Turning points of a triangle: bar, price. Sides fall from 120 and rise from 100.
TURNS = [(0, 90), (20, 120), (25, 100), (36, 116), (42, 104), (47, 111), (50, 109)]


def bars(turns, extra=()):
    at, price = zip(*turns)
    close = np.r_[np.interp(np.arange(at[-1] + 1), at, price), list(extra)]
    index = pd.date_range("2024-01-01", periods=len(close), freq="h")
    return pd.DataFrame({"O": close, "H": close, "L": close, "C": close}, index=index)


@pytest.mark.parametrize("close,side", [(116, 1), (103, -1), (110, 0)])
def test_break_of_a_drawn_triangle(close, side):
    out = triangle_frame(bars(TURNS, [close]), STUDY, 1)
    before = out.iloc[-2]
    assert before["length"] == 31  # from the high at bar 20 to bar 50
    # The upper side runs through 120 and 116, the lower one through 100 and 104.
    assert before["upper"] == pytest.approx(120 - 4 / 16 * 31)
    assert before["lower"] == pytest.approx(100 + 4 / 17 * 26)
    assert out["triangle_break"].iloc[-1] == side
    assert out["trend"].iloc[-1] == 0  # no bars as long as the triangle before it


def test_a_mirrored_triangle_breaks_the_other_way():
    prices = 220 - bars(TURNS, [116])
    assert triangle_frame(prices, STUDY, 1)["triangle_break"].iloc[-1] == -1


@pytest.mark.parametrize(
    "turns",
    [
        [*TURNS[:3], (36, 121), *TURNS[4:]],  # a new high
        [*TURNS[:4], (42, 99), *TURNS[5:]],  # a new low
        [
            (0, 90),
            (20, 120),
            (25, 100),
            (35, 119.5),
            (42, 100.5),
            (50, 110),
        ],  # parallel
    ],
)
def test_shapes_that_are_no_triangle_from_the_first_high(turns):
    out = triangle_frame(bars(turns), STUDY, 1)
    assert out["length"].iloc[-1] != 31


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


def test_later_bars_never_change_the_inputs():
    prices = walk(1, 1500)
    changed = prices.copy()
    changed.iloc[1000:] *= 2
    outcomes = ["move", "excursion", "end", "period"]
    before, after = (
        triangle_frame(p, STUDY, 24).drop(columns=outcomes)[:1000]
        for p in (prices, changed)
    )
    pd.testing.assert_frame_equal(before, after)
    assert before["triangle_break"].ne(0).any()


@pytest.mark.parametrize("planted", [False, True])
def test_only_a_planted_follow_through_is_found(planted):
    study = TriangleStudy(split="2013-01-01", tests=4)
    markets = {}
    for seed in range(6):
        prices = walk(seed)
        if planted:
            side = triangle_frame(prices, study, 24)["triangle_break"].to_numpy()
            push = np.zeros(len(prices))
            for i in spaced(side != 0, 72):
                push[i + 1 : i + 25] += side[i] * 0.4
            prices = prices.add(np.cumsum(push), axis=0)
        markets[f"S{seed}"] = prices
    tests = analyze_triangles(markets, study, 24)["tests"]
    assert tests[FOLLOW]["passes"] is planted
    assert tests[CARRY]["passes"] is planted
