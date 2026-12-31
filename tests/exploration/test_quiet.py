"""Quiet-phase study: causal inputs, hand-calculated outcomes and pooled effects."""

import numpy as np
import pandas as pd
import pytest

from fwbg.exploration.quiet import (
    QuietStudy,
    analyze_quiet_phases,
    pooled_effect,
    phase_frame,
    spaced,
)

SMALL = QuietStudy(
    split="2024-01-03",
    lookback=3,
    scale_bars=2,
    rank_bars=4,
    trend_bars=2,
    recent_bars=1,
    quiet_rank=0.25,
)


def frame(rows, start="2024-01-01", freq="h"):
    index = pd.date_range(start, periods=len(rows), freq=freq)
    return pd.DataFrame(rows, columns=list("OHLC"), index=index, dtype=float)


def random_walk(n=6000, seed=1, start="2010-01-01"):
    rng = np.random.default_rng(seed)
    close = 1000 + np.cumsum(rng.standard_normal(n))
    open_ = np.r_[1000.0, close[:-1]]
    high = np.maximum(open_, close) + rng.random(n) * 0.5
    low = np.minimum(open_, close) - rng.random(n) * 0.5
    return frame(np.c_[open_, high, low, close], start=start, freq="4h")


def test_inputs_and_outcomes_match_hand_calculation():
    # True range is 2 until bar 7, then 1 for the window 8..10.
    rows = [(100, 101, 99, 100)] * 8 + [
        (100, 100.5, 99.5, 100),
        (100, 100.5, 99.5, 100),
        (100, 100.5, 99.5, 100.25),
        (101, 104, 100, 103),
        (103, 105, 98, 102),
    ]
    out = phase_frame(frame(rows), SMALL, horizon=2)
    row = out.iloc[10]
    assert row["scale"] == 2  # bars 6 and 7, not the quiet window itself
    assert row["ratio"] == 0.5
    assert row["quiet"] and row["duration"] == 1
    assert row["position"] == 0.75
    assert row["contraction"] == 1
    assert row["trend"] == 0
    # Entry 101 at the next open, close 102, high 105, low 98.
    assert row["move"] == 0.5
    assert row["excursion"] == 2
    # Bar 11 closes above 100.5, the high of bars 8..10.
    assert out["breakout"].iloc[10] == 0
    assert out["breakout"].iloc[11] == 1
    assert out["distance"].iloc[11] == pytest.approx(2.5 / out["scale"].iloc[11])


def test_later_bars_never_change_the_inputs():
    prices = random_walk(1500)
    changed = prices.copy()
    changed.iloc[1000:] *= 3
    outcomes = ["move", "excursion", "end"]
    study = QuietStudy(split="2010-06-01")
    before = phase_frame(prices, study, 24).drop(columns=outcomes).iloc[:1000]
    after = phase_frame(changed, study, 24).drop(columns=outcomes).iloc[:1000]
    pd.testing.assert_frame_equal(before, after)
    assert before["quiet"].any()


def test_spaced_decisions_do_not_overlap():
    mask = np.array([0, 1, 1, 1, 0, 1, 1], dtype=bool)
    assert spaced(mask, 3).tolist() == [1, 5]


def test_pooled_effect_compares_only_inside_a_symbol():
    # A: 3 of 4 pairs ordered right (+0.25). B: its single pair is wrong (-0.5).
    samples = [
        (np.array([1, 1, 0, 0], bool), np.array([4.0, 2, 3, 1]), np.zeros(4, int)),
        (np.array([1, 0], bool), np.array([100.0, 200]), np.zeros(2, int)),
    ]
    result = pooled_effect(samples, months=1, factor=0.5)
    assert result["effect"] == pytest.approx((0.5 * 2 - 0.5) / 5)
    assert result["markets"] == 2 and result["same_sign"] == 1


def test_random_walks_produce_no_finding_and_a_planted_move_is_found():
    study = QuietStudy(split="2011-06-01")
    walks = {f"S{i}": random_walk(seed=i) for i in range(6)}
    noise = analyze_quiet_phases(walks, study, 24)
    directional = [k for k in noise["tests"] if k[0] in "BC"]
    assert not any(noise["tests"][k]["passes"] for k in directional)

    planted = {}
    for name, prices in walks.items():
        inputs = phase_frame(prices, study, 24)
        prices = prices.copy()
        # After each spaced quiet decision the price drifts the way the prior trend went.
        for i in spaced(inputs["quiet"].to_numpy(), 48):
            drift = np.zeros(len(prices))
            steps = np.arange(1, 25)
            drift[i + 1 : i + 25] = steps[: len(prices) - i - 1] * 0.5
            drift[i + 25 :] = 12
            sign = np.sign(inputs["trend"].iloc[i])
            prices = prices.add(pd.Series(drift * sign, prices.index), axis=0)
        planted[name] = prices + 5000
    found = analyze_quiet_phases(planted, study, 24)
    assert found["tests"]["B:trend"]["passes"]


def test_outcomes_crossing_the_split_belong_to_no_period():
    out = phase_frame(random_walk(1500), QuietStudy(split="2010-06-01"), 24)
    split = pd.Timestamp("2010-06-01")
    period = out["period"]
    assert (out["end"][period == "discovery"] < split).all()
    assert (out.index[period == "confirmation"] >= split).all()
    assert period[out["end"].isna()].eq("").all()


def test_extended_phase_matches_hand_calculation():
    study = QuietStudy(
        split="2024-01-03",
        lookback=2,
        scale_bars=2,
        rank_bars=2,
        quiet_rank=1,
        trend_bars=1,
        recent_bars=1,
        extend=1.5,
        min_bars=4,
        max_bars=10,
    )
    # Bars 4..8 stay inside 99..102; bar 3 would widen the box beyond 1.5 times 2.
    rows = [(90, 92, 88, 90)] * 2 + [(94, 96, 92, 94), (98, 100, 96, 100)]
    rows += [(100, 102, 100, 101)] + [(100, 101, 99, 100)] * 4
    rows += [(101, 104, 101, 103), (103, 104, 102, 103)]
    out = phase_frame(frame(rows), study, horizon=1)
    row = out.iloc[8]
    assert row["quiet"] and row["duration"] == 5
    assert row["scale"] == 6  # true ranges of bars 2 and 3: |96-90| and |100-94|
    assert row["ratio"] == pytest.approx(3 / 6 / np.sqrt(5))
    assert row["position"] == pytest.approx(1 / 3)
    assert row["trend"] == 1  # bar 2 to bar 3: 94 to 100
    # Bar 9 closes above the phase's 102, not merely above the core window's 101.
    assert out["breakout"].iloc[9] == 1
    assert out["distance"].iloc[9] == pytest.approx(1 / out["scale"].iloc[9])


def test_a_drifting_window_is_no_extended_phase():
    prices = random_walk(3000)
    study = QuietStudy(split="2010-06-01", extend=1.25, min_bars=36, max_drift=0.5)
    out = phase_frame(prices, study, 24)
    phases = out[out["quiet"]]
    assert len(phases) and len(phases) < out["core_quiet"].sum()
    assert (phases["duration"] >= 36).all()
    for time, row in phases.iterrows():
        i = prices.index.get_loc(time)
        first = i - int(row["duration"]) + 1
        box = prices.iloc[first : i + 1]
        height = box["H"].max() - box["L"].min()
        drift = abs(prices["C"].iloc[i] - prices["C"].iloc[first - 1])
        assert drift <= 0.5 * height


def test_later_bars_never_change_extended_phases():
    prices = random_walk(1500)
    changed = prices.copy()
    changed.iloc[1000:] *= 3
    study = QuietStudy(split="2010-06-01", extend=1.25)
    before, after = (
        phase_frame(p, study, 24).drop(columns=["move", "excursion", "end"]).iloc[:1000]
        for p in (prices, changed)
    )
    pd.testing.assert_frame_equal(before, after)
    assert before["quiet"].any()


def test_a_market_without_discovery_bars_stays_out_of_the_large_move_test():
    rng = np.random.default_rng(5)
    close = 1000 + np.cumsum(rng.standard_normal(6000))
    early = pd.DataFrame(
        {"O": close, "H": close + 1, "L": close - 1, "C": close},
        index=pd.date_range("2020-01-01", periods=6000, freq="h"),
    )
    late = early.set_axis(early.index + pd.DateOffset(years=5))
    study = QuietStudy(split="2020-05-01")
    alone = analyze_quiet_phases({"A": early}, study, 24)
    both = analyze_quiet_phases({"A": early, "B": late}, study, 24)
    assert both["groups"]["A"]["confirmation"] == alone["groups"]["A"]["confirmation"]


def test_a_market_with_only_warm_up_bars_before_the_split_has_no_large_label():
    rng = np.random.default_rng(5)
    close = 1000 + np.cumsum(rng.standard_normal(3000))
    prices = pd.DataFrame(
        {"O": close, "H": close + 1, "L": close - 1, "C": close},
        index=pd.date_range("2020-01-01", periods=3000, freq="h"),
    )
    study = QuietStudy(split=str(prices.index[100]))
    result = analyze_quiet_phases({"A": prices}, study, 24)
    assert result["groups"]["A"]["confirmation"]["other"]["count"] == 0


def test_flat_bars_give_no_infinite_outcome():
    index = pd.date_range("2020-01-01", periods=600, freq="h")
    close = np.r_[np.full(300, 100.0), 100 + np.arange(300.0)]
    prices = pd.DataFrame({c: close for c in "OHLC"}, index=index)
    frame = phase_frame(prices, QuietStudy(split="2020-01-15"), 24)
    assert not np.isinf(frame[["move", "excursion"]].to_numpy()).any()
