"""Parallel channels: drawn shapes, breaks and causality."""

import numpy as np
import pandas as pd
import pytest

from fwbg.exploration.channel import (
    ChannelRule,
    ChannelStudy,
    analyze_channels,
    channel_breaks,
    channel_features,
    channel_trades,
    daily_bars,
    find_channels,
    mean_true_range,
)

RULE = ChannelRule()


def bars(turns, extra=()):
    at, price = zip(*turns)
    close = np.r_[np.interp(np.arange(at[-1] + 1), at, price), list(extra)]
    index = pd.date_range("2024-01-01", periods=len(close), freq="h")
    return pd.DataFrame({"O": close, "H": close, "L": close, "C": close}, index=index)


def zigzag(shift, height=(20, 20), lead=40, swings=6, step=8):
    """A quiet lead-in (small mean true range), then swings between two lines
    that move by ``shift`` per bar."""
    turns = [(i, 100 + (i % 2)) for i in range(lead)]
    for k in range(swings + 1):
        bar = lead + k * step
        size = height[0] + (height[1] - height[0]) * k / swings
        turns.append((bar, 100 + shift * k * step + (size if k % 2 else 0)))
    return turns


@pytest.mark.parametrize("shift, kind", [(0.5, 1), (-0.5, -1), (0.0, 0)])
def test_drawn_channel_and_its_kind(shift, kind):
    prices = bars(zigzag(shift))
    found = find_channels(prices, RULE)
    last = found.iloc[-1]
    assert last["length"] >= 40
    assert last["kind"] == kind
    assert last["upper_slope"] == pytest.approx(shift, abs=0.05)
    assert last["lower_slope"] == pytest.approx(shift, abs=0.05)


def test_narrowing_swings_are_no_channel():
    found = find_channels(bars(zigzag(0.0, height=(24, 8))), RULE)
    assert found["length"].iloc[-1] == 0


@pytest.mark.parametrize("side", [1, -1])
def test_close_beyond_a_line_is_a_break(side):
    turns = zigzag(0.0)
    level = 135 if side > 0 else 85
    prices = bars(turns, [level])
    events = channel_breaks(prices, RULE)
    assert events["bar"].iloc[-1] == len(prices) - 1
    assert events["side"].iloc[-1] == side
    assert events["kind"].iloc[-1] == 0


def test_no_second_break_from_the_same_channel():
    events = channel_breaks(bars(zigzag(0.0), [135, 140, 145]), RULE)
    assert (events["bar"] >= len(bars(zigzag(0.0)))).sum() == 1


def walk(seed, n=3000):
    rng = np.random.default_rng(seed)
    close = 5000 + np.cumsum(rng.standard_normal(n))
    frame = pd.DataFrame(
        {"O": np.r_[5000, close[:-1]], "C": close},
        index=pd.date_range("2010-01-01", periods=n, freq="4h"),
    )
    frame["H"] = frame.max(axis=1) + rng.random(n)
    frame["L"] = frame[["O", "C"]].min(axis=1) - rng.random(n)
    return frame


def test_breaks_do_not_depend_on_later_bars():
    prices = walk(3)
    full = channel_breaks(prices, RULE)
    cut = channel_breaks(prices.iloc[:2000], RULE)
    assert len(cut)
    pd.testing.assert_frame_equal(cut, full[full["bar"] < 2000])


def test_a_close_within_the_margin_is_no_break():
    # Upper line at 120, mean true range about 2: 120.2 stays within the margin.
    events = channel_breaks(bars(zigzag(0.0), [120.2]), RULE)
    assert not (events["bar"] == len(bars(zigzag(0.0)))).any()


def test_features_of_a_drawn_break():
    prices = bars(zigzag(0.5), [152])
    event = channel_breaks(prices, RULE).iloc[-1]
    features = channel_features(prices, channel_breaks(prices, RULE)).iloc[-1]
    assert features["length"] == event["bar"] - event["start"]
    assert features["confirmations"] >= 2
    assert features["crossings"] >= 3
    assert features["height"] > 3


def test_impulse_is_the_move_before_the_channel_in_break_direction():
    prices = walk(3)
    events = channel_breaks(prices, RULE)
    features = channel_features(prices, events)
    row = next(i for i, e in enumerate(events.itertuples()) if e.start > 200)
    event = events.iloc[row]
    start, bar = int(event["start"]), int(event["bar"])
    move = prices["C"].iloc[start] - prices["C"].iloc[start - 20]
    scale = mean_true_range(prices, RULE).iloc[bar - 1]
    assert features["impulse"].iloc[row] == pytest.approx(event["side"] * move / scale)


def test_trades_target_the_channel_height_and_mirror_the_reverse():
    # After the break upwards the price runs far: break target, reverse stop.
    prices = bars(zigzag(0.0), [123, 128, 135, 150, *[165] * 72])
    trade = channel_trades(prices, RULE, 72).iloc[-1]
    assert trade["break_target"] and trade["reverse_stop"]
    assert trade["edge"] == 1


def test_sunday_bars_join_monday():
    index = pd.date_range("2024-01-05 20:00", "2024-01-08 02:00", freq="h")
    index = index[(index.dayofweek != 5)]
    index = index[~((index.dayofweek == 6) & (index.hour < 22))]
    close = np.arange(len(index), dtype=float)
    hours = pd.DataFrame({c: close for c in "OHLC"}, index=index)
    days = daily_bars(hours)
    assert list(days.index.dayofweek) == [4, 0]
    assert days["O"].iloc[1] == hours.loc["2024-01-07 22:00", "O"]
    assert days["C"].iloc[1] == close[-1]


@pytest.mark.parametrize("horizon", [24])
def test_analysis_answers_seven_questions(horizon):
    study = ChannelStudy(split="2011-04-01", tests=21)
    result = analyze_channels({"A": walk(1), "B": walk(2)}, study, horizon)
    assert len(result["tests"]) == 7
    for test in result["tests"].values():
        assert set(test) == {"discovery", "confirmation", "passes"}


def test_a_market_without_discovery_trades_joins_no_median_split():
    early, late = walk(1), walk(2)
    late.index = late.index + pd.DateOffset(years=5)
    study = ChannelStudy(split="2011-04-01")
    name = "edge of the break: long vs short channels"
    alone = analyze_channels({"A": early}, study, 24)["groups"][name]
    both = analyze_channels({"A": early, "B": late}, study, 24)["groups"][name]
    assert both["confirmation"] == alone["confirmation"]
