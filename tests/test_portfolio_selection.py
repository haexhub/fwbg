"""Cross-sectional selection: hand-calculated fills, costs, exits and causality."""

import numpy as np
import pandas as pd
import pytest

from fwbg.portfolio.selection import SelectionSettings, _shadow, run_selection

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


def run(
    price_frame, signal_frame, exits=NO_EXITS, benchmark=FLAT, start=None, **changes
):
    return run_selection(
        price_frame, signal_frame, exits, benchmark, settings(**changes), start=start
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
    [
        {"top_n": 0},
        {"rebalance": "daily"},
        {"max_volume_share": 0},
        {"min_fee": -1},
        {"random_draws": 0},
    ],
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


FLAT_PATH = np.full(len(DATES), 10.0)
ROTATION = signals(
    ("2024-01-10", "A", 2), ("2024-01-10", "B", 1), ("2024-02-10", "B", 3)
)


def exit_rows(*rows):
    frame = pd.DataFrame(rows, columns=["symbol", "last_date", "final_return"])
    frame["last_date"] = pd.to_datetime(frame["last_date"])
    return frame


@pytest.mark.parametrize(
    ("costs", "sale_cost", "bought"),
    [
        # 1000 buys 1000/1.01 of A, which doubles; the sale pays 1 %.
        (dict(one_way_cost_bps=100), 20 / 1.01, 1980 / 1.01 / 1.01),
        # 990 of A doubles to 1980; the sale and the purchase pay 10 each.
        (dict(min_fee=10.0), 10.0, 1960.0),
    ],
)
def test_rotation_pays_for_the_sale_and_the_purchase(costs, sale_cost, bought):
    frame = prices({"A": step(10, 20, "2024-02-15"), "B": FLAT_PATH})
    result = run(frame, ROTATION, **costs)
    _, sale, purchase = result.trades.itertuples()
    assert (sale.symbol, purchase.symbol) == ("A", "B")
    assert sale.notional == pytest.approx(
        -2000 / 1.01 if "min_fee" not in costs else -1980
    )
    assert sale.cost == pytest.approx(sale_cost)
    assert purchase.notional == pytest.approx(bought)
    assert result.equity["selection"].iloc[-1] == pytest.approx(bought)


def test_sale_without_a_price_happens_at_the_next_close():
    path = step(10.0, 20.0, "2024-03-05")
    path[DATES.get_loc(pd.Timestamp("2024-03-01"))] = np.nan
    result = run(prices({"A": path, "B": FLAT_PATH}), ROTATION)
    sale = result.trades[result.trades["notional"] < 0].iloc[0]
    assert sale["execution_date"] == pd.Timestamp("2024-03-04")
    assert sale["decision_date"] == pd.Timestamp("2024-02-29")
    assert result.equity["selection"].iloc[-1] == pytest.approx(1000.0)


def test_sale_that_cannot_cover_its_fee_stays_pending():
    frame = prices({"A": FLAT_PATH, "B": FLAT_PATH})
    thin = (frame["symbol"] == "A") & (frame["date"] == pd.Timestamp("2024-03-01"))
    frame.loc[thin, "dollar_volume"] = 5.0
    result = run(frame, ROTATION, min_fee=10.0)
    sale = result.trades[result.trades["notional"] < 0].iloc[0]
    assert sale["execution_date"] == pd.Timestamp("2024-03-04")
    assert sale["notional"] == pytest.approx(-990.0)


def test_fill_is_capped_by_the_volume_of_the_execution_day():
    frame = prices({"A": FLAT_PATH})
    frame.loc[frame["date"] == pd.Timestamp("2024-02-01"), "dollar_volume"] = 100.0
    result = run(frame, signals(("2024-01-10", "A", 1)), max_volume_share=0.1)
    assert result.trades.iloc[0]["notional"] == pytest.approx(10.0)


def test_random_pick_trades_when_the_selection_trades():
    for draw in range(20):
        choose = _shadow(settings(), draw, np.ones((4, 3)))
        classes = {0: 0, 1: 0, 2: 0}
        [before] = choose(0, [0], classes)
        assert choose(1, [0], classes) == [before]
        assert choose(2, [1], classes) != [before]


def test_universe_pays_for_moving_to_cash():
    # the signal expires before the February decision
    result = run(
        prices({"A": FLAT_PATH}),
        signals(("2024-01-20", "A", 1)),
        one_way_cost_bps=100,
        max_signal_age_days=30,
    )
    assert result.equity["universe"].iloc[-1] == pytest.approx(1000 * 0.99 * 0.99)


@pytest.mark.parametrize(
    ("costs", "expected"),
    [(dict(one_way_cost_bps=100), 1000 / 1.01), (dict(min_fee=2000.0), 1000.0)],
)
def test_benchmark_purchase_is_sized_like_an_order(costs, expected):
    result = run(prices({"A": FLAT_PATH}), signals(("2024-01-10", "A", 1)), **costs)
    assert result.equity["benchmark"].iloc[-1] == pytest.approx(expected)


@pytest.mark.parametrize("value", [np.nan, -1.5])
def test_rejects_impossible_exit_returns(value):
    with pytest.raises(ValueError, match="final_return"):
        run(
            prices({"A": FLAT_PATH}),
            signals(("2024-01-10", "A", 1)),
            exits=exit_rows(("A", "2024-02-14", value)),
        )


def test_rejects_two_exits_of_one_symbol():
    with pytest.raises(ValueError, match="twice"):
        run(
            prices({"A": FLAT_PATH}),
            signals(("2024-01-10", "A", 1)),
            exits=exit_rows(("A", "2024-01-05", 0.0), ("A", "2024-02-14", 0.0)),
        )


def test_exit_of_an_earlier_listing_is_ignored():
    path = FLAT_PATH.copy()
    path[DATES.get_loc(pd.Timestamp("2024-02-20"))] = np.nan
    result = run(
        prices({"A": path}),
        signals(("2024-01-10", "A", 1)),
        exits=exit_rows(("A", "2024-01-05", -0.9)),
    )
    assert len(result.trades) == 1
    assert result.equity["selection"].iloc[-1] == pytest.approx(1000.0)


def gap(*days):
    path = np.full(len(DATES), 10.0)
    for day in days:
        path[DATES.get_loc(pd.Timestamp(day))] = np.nan
    return path


def test_volume_capped_sale_continues_on_later_sessions():
    frame = prices({s: np.full(len(DATES), 10.0) for s in "AB"}, volume=20_000.0)
    late = (frame["symbol"] == "A") & (frame["date"] >= pd.Timestamp("2024-02-05"))
    frame.loc[late, "dollar_volume"] = 3000.0
    sig = signals(
        ("2024-01-10", "A", 2), ("2024-01-10", "B", 1), ("2024-02-10", "B", 3)
    )
    result = run(frame, sig, max_volume_share=0.1)
    sales = result.trades[
        (result.trades["symbol"] == "A") & (result.trades["notional"] < 0)
    ]
    assert list(sales["notional"]) == pytest.approx([-300.0, -300.0, -300.0, -100.0])
    assert sales["execution_date"].iloc[-1] == pd.Timestamp("2024-03-06")


def test_rejects_a_benchmark_that_runs_past_the_prices():
    frame = prices({"A": np.full(len(DATES) - 1, 10.0)}, dates=DATES[:-1])
    with pytest.raises(ValueError, match="past the last price"):
        run(frame, signals(("2024-01-10", "A", 1)))


def test_random_pick_trades_only_when_the_real_one_does():
    # 20 names give four per volume class, so A has stand-ins to be drawn from
    others = [f"B{i:02d}" for i in range(19)]
    frame = prices({s: np.full(len(DATES), 10.0) for s in ["A", *others]})
    # every name but the real pick A has a stale signal at the second decision
    sig = signals(
        ("2024-01-10", "A", 9),
        *[("2024-01-10", name, 1) for name in others],
        ("2024-02-20", "A", 9),
    )
    result = run(
        frame, sig, max_signal_age_days=30, one_way_cost_bps=100, random_draws=20
    )
    assert len(result.trades) == 1
    assert result.random_final == pytest.approx(1000 / 1.01)


def test_start_opens_a_new_account_with_the_decision_before_it():
    frame = prices(
        {"A": step(10, 20, "2024-02-15"), "B": step(10, 15, "2024-03-15")}, volume=1e9
    )
    ranks = signals(("2024-01-10", "A", 2), ("2024-02-20", "B", 3))
    rising = pd.Series(np.linspace(100, 160, len(DATES)), index=DATES)
    result = run(
        frame,
        ranks,
        benchmark=rising,
        start=pd.Timestamp("2024-03-01"),
        one_way_cost_bps=100,
    )
    # The February trade and its doubling stay outside; 29 February decides, 1 March fills.
    first = result.trades.iloc[0]
    assert (first["symbol"], first["decision_date"], first["execution_date"]) == (
        "B",
        pd.Timestamp("2024-02-29"),
        pd.Timestamp("2024-03-01"),
    )
    equity = result.equity
    assert equity.index[0] == pd.Timestamp("2024-02-29")
    assert (equity.iloc[0] == 1000.0).all()
    assert equity["selection"].iloc[-1] == pytest.approx(1500 / 1.01)
    growth = rising.iloc[-1] / rising["2024-03-01"]
    assert equity["benchmark"].iloc[-1] == pytest.approx(1000 / 1.01 * growth)


def test_start_between_rebalances_waits_for_the_next_one():
    frame = prices({"A": np.full(len(DATES), 10.0)})
    result = run(
        frame, signals(("2024-01-10", "A", 1)), start=pd.Timestamp("2024-02-02")
    )
    assert result.trades["execution_date"].min() == pd.Timestamp("2024-03-01")


def test_history_before_the_start_does_not_change_the_result():
    names = {"A": np.full(len(DATES), 10.0), "B": step(10, 12, "2024-03-10")}
    ranks = signals(("2024-02-20", "B", 3), ("2024-02-20", "A", 1))
    earlier = pd.concat([signals(("2024-01-10", "A", 9)), ranks], ignore_index=True)
    start = pd.Timestamp("2024-03-01")
    one, two = (run(prices(names), s, start=start) for s in (ranks, earlier))
    pd.testing.assert_frame_equal(one.equity, two.equity)
    pd.testing.assert_frame_equal(one.trades, two.trades)


def test_start_holds_cash_until_a_signal_is_eligible():
    frame = prices({"A": np.full(len(DATES), 10.0)})
    ranks = signals(("2024-02-20", "A", 1))
    rising = pd.Series(np.linspace(100, 160, len(DATES)), index=DATES)
    result = run(frame, ranks, benchmark=rising, start=pd.Timestamp("2024-02-01"))
    assert result.equity.index[0] == pd.Timestamp("2024-01-31")
    assert (result.equity["selection"][:"2024-02-29"] == 1000.0).all()
    assert result.trades["execution_date"].min() == pd.Timestamp("2024-03-01")
    # The benchmark is bought at the start, not when the signals begin.
    growth = rising["2024-02-29"] / rising["2024-02-01"]
    assert result.equity["benchmark"]["2024-02-29"] == pytest.approx(1000 * growth)
