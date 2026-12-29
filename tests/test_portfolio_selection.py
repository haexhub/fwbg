"""Cross-sectional selection: hand-calculated fills, costs, exits and causality."""

import numpy as np
import pandas as pd
import pytest

from fwbg.portfolio.selection import SelectionSettings, run_selection

DATES = pd.bdate_range("2024-01-02", "2024-03-29")


def settings(**changes):
    values = dict(
        rebalance="monthly",
        top_n=1,
        min_raw_price=1.0,
        min_dollar_volume=0.0,
        one_way_cost_bps=0.0,
        min_fee=0.0,
        max_volume_share=1.0,
        initial_capital=1000.0,
        missing_exit_return=-0.5,
        random_draws=5,
        seed=1,
        max_signal_age_days=365,
        max_gap_sessions=3,
    )
    return SelectionSettings(**{**values, **changes})


def prices(paths, dates=DATES, volume=1e9):
    rows = []
    for symbol, path in paths.items():
        series = pd.Series(path, index=dates, dtype=float)
        for date, close in series.dropna().items():
            rows.append((date, symbol, close, close, volume))
    return pd.DataFrame(
        rows,
        columns=["date", "symbol", "close_total_return", "close_raw", "dollar_volume"],
    )


def signals(*rows):
    frame = pd.DataFrame(rows, columns=["known_date", "symbol", "score"])
    frame["known_date"] = pd.to_datetime(frame["known_date"])
    return frame


NO_EXITS = pd.DataFrame(columns=["symbol", "last_date", "final_return"])
FLAT = pd.Series(100.0, index=DATES)


def step(before, after, on):
    return np.where(DATES < pd.Timestamp(on), before, after)


def run(price_frame, signal_frame, exits=NO_EXITS, benchmark=FLAT, **changes):
    return run_selection(
        price_frame, signal_frame, exits, benchmark, settings(**changes)
    )


# January completes on 1 February: the decision day is 31 January, the fill 1 February.
def test_buys_top_score_at_next_close_with_costs():
    frame = prices({"A": step(10, 20, "2024-02-15"), "B": np.full(len(DATES), 10.0)})
    result = run(
        frame,
        signals(("2024-01-10", "A", 2), ("2024-01-10", "B", 1)),
        one_way_cost_bps=100,
    )
    buy = result.trades.iloc[0]
    assert (buy["symbol"], buy["execution_date"]) == ("A", pd.Timestamp("2024-02-01"))
    # 1000 cash buys notional x with x * 1.01 = 1000; the price then doubles.
    assert buy["notional"] == pytest.approx(1000 / 1.01)
    assert result.equity["selection"].iloc[-1] == pytest.approx(2000 / 1.01)


def test_minimum_fee_applies_per_order():
    frame = prices({"A": np.full(len(DATES), 10.0)})
    result = run(frame, signals(("2024-01-10", "A", 1)), min_fee=10.0)
    assert result.trades.iloc[0]["cost"] == pytest.approx(10.0)
    assert result.equity["selection"].iloc[-1] == pytest.approx(990.0)


def test_signal_known_on_the_decision_day_waits_a_period():
    frame = prices({"A": np.full(len(DATES), 10.0)})
    result = run(frame, signals(("2024-01-31", "A", 1)))
    assert result.trades.iloc[0]["execution_date"] == pd.Timestamp("2024-03-01")


def test_stale_signal_is_not_eligible():
    frame = prices({"A": np.full(len(DATES), 10.0)})
    with pytest.raises(ValueError, match="no eligible"):
        run(frame, signals(("2023-01-10", "A", 1)), max_signal_age_days=30)


def test_price_floor_uses_the_raw_price():
    frame = prices({"A": np.full(len(DATES), 10.0), "B": np.full(len(DATES), 10.0)})
    frame.loc[frame["symbol"] == "A", "close_raw"] = 0.5
    result = run(frame, signals(("2024-01-10", "A", 2), ("2024-01-10", "B", 1)))
    assert set(result.trades["symbol"]) == {"B"}


def test_order_is_capped_by_dollar_volume():
    frame = prices({"A": np.full(len(DATES), 10.0)}, volume=2000.0)
    result = run(frame, signals(("2024-01-10", "A", 1)), max_volume_share=0.1)
    assert result.trades.iloc[0]["notional"] == pytest.approx(200.0)
    assert len(result.trades) == 1


@pytest.mark.parametrize(
    ("entry", "expected"),
    [([("A", "2024-02-14", 0.2)], 1200.0), ([], 500.0)],
)
def test_vanished_share(entry, expected):
    path = np.where(DATES <= pd.Timestamp("2024-02-14"), 10.0, np.nan)
    frame = prices({"A": path, "B": np.full(len(DATES), 10.0)})
    exits = pd.DataFrame(entry, columns=["symbol", "last_date", "final_return"])
    exits["last_date"] = pd.to_datetime(exits["last_date"])
    result = run(frame, signals(("2024-01-10", "A", 1)), exits=exits)
    assert result.equity["selection"].iloc[-1] == pytest.approx(expected)
    assert result.unrecorded_exits == (0 if entry else 1)


def test_later_data_does_not_change_earlier_decisions():
    rng = np.random.default_rng(0)
    paths = {s: 10 * np.exp(rng.normal(0, 0.02, len(DATES)).cumsum()) for s in "ABCD"}
    base = signals(
        ("2024-01-10", "A", 2), ("2024-01-10", "B", 1), ("2024-02-10", "C", 3)
    )
    first = run(prices(paths), base, top_n=2)
    cut = pd.Timestamp("2024-03-04")
    changed = {s: np.where(DATES > cut, p * 3, p) for s, p in paths.items()}
    late = pd.concat([base, signals(("2024-03-20", "D", 9))], ignore_index=True)
    second = run(prices(changed), late, top_n=2)
    for one, two in ((first.trades, second.trades), (first.equity, second.equity)):
        a = (
            one[one["execution_date"] <= cut]
            if "execution_date" in one
            else one.loc[:cut]
        )
        b = (
            two[two["execution_date"] <= cut]
            if "execution_date" in two
            else two.loc[:cut]
        )
        pd.testing.assert_frame_equal(a, b)


def test_comparators_and_determinism():
    frame = prices({s: np.full(len(DATES), 10.0) for s in "ABC"})
    sig = signals(
        ("2024-01-10", "A", 3), ("2024-01-10", "B", 2), ("2024-01-10", "C", 1)
    )
    benchmark = pd.Series(step(100, 110, "2024-02-15"), index=DATES)
    one, two = (
        run(frame, sig, benchmark=benchmark),
        run(frame, sig, benchmark=benchmark),
    )
    assert list(one.equity.columns) == ["selection", "universe", "benchmark", "cash"]
    assert one.equity["benchmark"].iloc[-1] == pytest.approx(1100.0)
    assert one.equity["universe"].iloc[-1] == pytest.approx(1000.0)
    assert len(one.random_final) == 5
    assert np.array_equal(one.random_final, two.random_final)
    pd.testing.assert_frame_equal(one.trades, two.trades)


@pytest.mark.parametrize(
    "changes",
    [{"top_n": 0}, {"rebalance": "daily"}, {"max_volume_share": 0}, {"min_fee": -1}],
)
def test_rejects_invalid_settings(changes):
    with pytest.raises(ValueError):
        settings(**changes).validate()


def test_universe_takes_the_loss_of_a_vanished_share():
    path = np.where(DATES <= pd.Timestamp("2024-02-14"), 10.0, np.nan)
    frame = prices({"A": path, "B": np.full(len(DATES), 10.0)})
    result = run(frame, signals(("2024-01-10", "A", 2), ("2024-01-10", "B", 1)))
    # half in each name, A is written off at -50 %
    assert result.equity["universe"].iloc[-1] == pytest.approx(750.0)


def test_one_missing_session_does_not_block_a_sale():
    path = np.full(len(DATES), 10.0)
    path[DATES.get_loc(pd.Timestamp("2024-02-20"))] = np.nan
    frame = prices({"A": path, "B": np.full(len(DATES), 10.0)})
    sig = signals(
        ("2024-01-10", "A", 2), ("2024-01-10", "B", 1), ("2024-02-10", "B", 3)
    )
    result = run(frame, sig)
    march = result.trades[result.trades["execution_date"] == pd.Timestamp("2024-03-01")]
    assert list(march["symbol"]) == ["A", "B"]


def test_rejects_price_days_missing_from_the_calendar():
    frame = prices({"A": np.full(len(DATES), 10.0)})
    with pytest.raises(ValueError, match="calendar"):
        run(frame, signals(("2024-01-10", "A", 1)), benchmark=FLAT.drop(DATES[5]))
