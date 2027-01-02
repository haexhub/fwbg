"""Accounting, stop ordering, corporate actions and causal daily signals."""

from dataclasses import replace
import hashlib
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from fwbg.portfolio.swing import (
    RULES,
    SwingSettings,
    indicators,
    rebalance,
    run_swing,
    validate_bars,
)
from fwbg.portfolio.swing_event_study import run_event_open_close_study
from fwbg.portfolio.swing_data import adjust_etf
from fwbg.portfolio.swing_study import worst_p


def bars_from_close(close):
    """Expand a close series into identical bid/ask OHLC bars with zero spread."""
    return pd.DataFrame(
        {
            f"{side}_{field}": close
            for side in ("bid", "ask")
            for field in ("open", "high", "low", "close")
        }
    )


@pytest.fixture
def flat_bars():
    """Provide flat daily bars with enough warm-up history for swing indicators."""
    return bars_from_close(
        pd.Series(100.0, index=pd.bdate_range("2018-01-01", "2019-02-28"))
    )


def test_leverage_target_is_self_financed_after_bidask_and_fees():
    """Purchases and sales achieve target leverage after spreads and commissions."""
    cash, q, delta, fill, fee = rebalance(10000.0, 0.0, 100.0, 102.0, 1.5, 0.001)
    assert fill == 102
    assert cash == pytest.approx(10000 - q * 102 - fee)
    assert q * 100 / (cash + q * 100) == pytest.approx(1.5)
    assert fee == pytest.approx(delta * 102 * 0.001)
    next_cash, next_q, delta, fill, fee = rebalance(cash, q, 80.0, 82.0, 1.5, 0.001)
    assert delta < 0
    assert fill == 80
    assert next_q * 80 / (next_cash + next_q * 80) == pytest.approx(1.5)


def test_buy_hold_uses_ask_and_cash_has_no_yield(flat_bars):
    """Buy-and-hold pays the ask and fees once while idle cash earns nothing."""
    for field in ("open", "high", "low", "close"):
        flat_bars[f"ask_{field}"] += 2
    settings = SwingSettings("buy_hold", end="2019-01-31", cost_bps=10)
    result = run_swing(flat_bars, settings)
    expected = 10000 / (102 * 1.001) * 100
    np.testing.assert_allclose(result.equity.iloc[1:], expected)
    assert len(result.ledger) == 1
    idle = run_swing(flat_bars, replace(settings, rule="rsi_sma"))
    assert idle.equity.eq(10000).all()
    assert idle.positions.funding.eq(0).all()


def test_financing_charges_actual_borrow_for_weekend_calendar_days(flat_bars):
    """Monday funding includes three calendar days of actual borrowed cash."""
    settings = SwingSettings(
        "buy_hold",
        start="2019-01-04",
        end="2019-01-08",
        leverage=1.5,
        cost_bps=0,
        borrow_rate=0.08,
    )
    result = run_swing(flat_bars, settings)
    monday = result.positions.set_index("date").loc["2019-01-07"]
    assert monday.funding == pytest.approx(5000 * 0.08 * 3 / 365)
    assert result.equity.loc["2019-01-07"] == pytest.approx(10000 - monday.funding)
    assert monday.exposure == pytest.approx(1.5)


def test_new_high_cannot_raise_stop_retroactively_within_same_bar(flat_bars):
    """A bar's new high updates only the next bar's stop, including opening gaps."""
    flat_bars.loc["2019-01-04", ["bid_high", "ask_high"]] = 120
    flat_bars.loc["2019-01-04", ["bid_low", "ask_low"]] = 99
    flat_bars.loc["2019-01-04", ["bid_close", "ask_close"]] = 110
    flat_bars.loc["2019-01-07"] = 110
    features = indicators(flat_bars)
    features["breakout_entry"] = False
    features.loc["2019-01-03", "breakout_entry"] = True
    features["atr"] = 2.0
    settings = SwingSettings(
        "breakout_trail", start="2019-01-04", end="2019-01-07", cost_bps=0
    )
    with patch("fwbg.portfolio.swing.indicators", return_value=features):
        result = run_swing(flat_bars, settings)
    assert result.ledger.reason.tolist() == ["entry", "gap_stop"]
    assert result.ledger.iloc[-1].fill == 110  # Worse than yesterday's 114 stop.
    assert result.equity.iloc[-1] == pytest.approx(11000)


def test_entry_bar_can_hit_initial_stop_and_cannot_capture_opening_jump(flat_bars):
    """An opening entry misses the prior jump and can hit its initial stop that day."""
    flat_bars.loc["2019-01-04"] = 200
    flat_bars.loc["2019-01-04", ["bid_low", "ask_low"]] = 190
    features = indicators(flat_bars)
    features["breakout_entry"] = False
    features.loc["2019-01-03", "breakout_entry"] = True
    features["atr"] = 2.0
    with patch("fwbg.portfolio.swing.indicators", return_value=features):
        result = run_swing(
            flat_bars,
            SwingSettings(
                "breakout_trail", start="2019-01-04", end="2019-01-04", cost_bps=0
            ),
        )
    assert result.ledger.reason.tolist() == ["entry", "intraday_stop"]
    assert result.ledger.iloc[-1].fill == 194
    assert result.equity.iloc[-1] == pytest.approx(9700)


def test_empty_prefix_ledger_matches_typed_filtered_ledger(flat_bars):
    features = indicators(flat_bars)
    features["breakout_entry"] = False
    features.loc["2019-01-10", "breakout_entry"] = True
    features["breakout_channel_exit"] = False
    with patch("fwbg.portfolio.swing.indicators", return_value=features):
        full = run_swing(
            flat_bars,
            SwingSettings("breakout_channel", start="2019-01-04", end="2019-02-28"),
        )
        prefix = run_swing(
            flat_bars,
            SwingSettings("breakout_channel", start="2019-01-04", end="2019-01-09"),
        )
    filtered = full.ledger.loc[full.ledger.date <= pd.Timestamp("2019-01-09")]
    assert prefix.ledger.equals(filtered)


def test_rsi_time_exit_is_at_next_open_after_ten_sessions(flat_bars):
    """Ten held sessions schedule an RSI time exit at the following session's open."""
    features = indicators(flat_bars)
    features["rsi_entry"] = False
    features.loc["2019-01-03", "rsi_entry"] = True
    features["rsi_level_exit"] = False
    with patch("fwbg.portfolio.swing.indicators", return_value=features):
        result = run_swing(
            flat_bars,
            SwingSettings(
                "rsi_level", start="2019-01-04", end="2019-01-22", cost_bps=0
            ),
        )
    assert result.ledger.reason.tolist() == ["entry", "time_exit"]
    assert result.ledger.iloc[-1].date == pd.Timestamp("2019-01-18")


def test_weekday_filtered_close_event_uses_next_open_and_same_close_exit():
    """The event rule applies its weekday filter only to the closed signal bar."""
    dates = pd.bdate_range("2019-01-07", periods=4)
    close = pd.Series([100.0, 90.0, 105.0, 110.0], index=dates)
    bars = bars_from_close(close)
    bars.loc[dates[2], ["bid_open", "ask_open"]] = [95.0, 97.0]
    bars.loc[dates[2], ["bid_close", "ask_close"]] = [105.0, 107.0]
    bars.loc[dates[2], ["bid_high", "ask_high"]] = [105.0, 107.0]
    bars.loc[dates[2], ["bid_low", "ask_low"]] = [95.0, 97.0]
    result = run_swing(
        bars,
        SwingSettings(
            "close_below_previous_open_close",
            start=str(dates[2].date()),
            end=str(dates[2].date()),
            cost_bps=0,
            entry_weekdays=(1,),
        ),
    )
    assert result.ledger.reason.tolist() == ["entry", "session_close_exit"]
    assert result.ledger.fill.tolist() == [97.0, 105.0]
    assert result.equity.iloc[-1] == pytest.approx(10000 * 105 / 97)
    assert result.positions.iloc[-1].quantity == 0
    assert result.round_trips.to_dict("records") == [
        {
            "entry_date": dates[2],
            "exit_date": dates[2],
            "return": pytest.approx(105 / 97 - 1),
        }
    ]


def test_weekday_filtered_close_event_accepts_only_configured_weekdays():
    """The event rule excludes down closes outside its configured weekdays."""
    dates = pd.bdate_range("2019-01-04", periods=7)
    close = pd.Series([110.0, 100.0, 95.0, 90.0, 85.0, 90.0, 95.0], index=dates)
    bars = bars_from_close(close)
    result = run_swing(
        bars,
        SwingSettings(
            "close_below_previous_open_close",
            start=str(dates[3].date()),
            end=str(dates[5].date()),
            cost_bps=0,
            entry_weekdays=(2, 3),
        ),
    )
    assert result.ledger.date.tolist() == [dates[4], dates[4], dates[5], dates[5]]
    assert result.ledger.reason.tolist() == ["entry", "session_close_exit"] * 2


def test_registered_event_study_writes_shared_engine_outputs(tmp_path):
    """The registered event path consumes one manifest-pinned market snapshot."""
    dates = pd.bdate_range("2017-01-02", "2021-12-31")
    rng = np.random.default_rng(2027)
    close = pd.Series(
        100 * np.exp(rng.normal(0.0002, 0.012, len(dates)).cumsum()), index=dates
    )
    bars = bars_from_close(close)
    data = tmp_path / "data"
    market_dir = data / "A"
    market_dir.mkdir(parents=True)
    bars.to_csv(market_dir / "bars.csv")
    digest = hashlib.sha256((market_dir / "bars.csv").read_bytes()).hexdigest()
    (data / "manifest.json").write_text(
        json.dumps({"markets": {"A": {"files": {"bars.csv": {"sha256": digest}}}}})
    )
    protocol = {
        "schema_version": 1,
        "study_type": "event_open_close",
        "base_currency": "USD",
        "initial_capital": 10000,
        "leverage": 1.0,
        "data_directory": "data",
        "warmup_start": "2017-01-02",
        "evaluation_start": "2017-01-02",
        "evaluation_end": "2021-12-31",
        "split_date": "2019-07-01",
        "cost_multiplier": 1.0,
        "markets": [{"symbol": "A", "cost_bps": 5}],
        "cases": [
            {
                "name": "event",
                "rule": "close_below_previous_open_close",
                "entry_weekdays": [2],
            },
            {
                "name": "control",
                "rule": "close_below_previous_open_close",
                "entry_weekdays": [0, 1, 3],
            },
        ],
        "validation": {
            "permutations": 1000,
            "seed": 2,
            "folds": 6,
            "initial_months": 24,
            "family_size": 9,
            "max_p_value": 0.0056,
        },
        "screen": {
            "minimum_round_trips": 8,
            "minimum_mean_return": 0.0001,
            "minimum_half_mean_return": 0.0002,
            "minimum_sharpe": 0.2,
            "maximum_drawdown": 0.5,
            "minimum_fold_fraction": 0.4,
        },
        "limitations": ["synthetic unit-test input"],
    }
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol))
    invalid_seed = {
        **protocol,
        "validation": {**protocol["validation"], "seed": -1},
    }
    invalid_path = tmp_path / "invalid.json"
    invalid_path.write_text(json.dumps(invalid_seed))
    with pytest.raises(ValueError, match="validation settings"):
        run_event_open_close_study(
            invalid_path, tmp_path / "invalid-output", invalid_seed
        )
    invalid_weekdays = {**protocol, "cases": [dict(case) for case in protocol["cases"]]}
    invalid_weekdays["cases"][1]["entry_weekdays"] = [7]
    invalid_path.write_text(json.dumps(invalid_weekdays))
    with pytest.raises(ValueError, match="weekdays"):
        run_event_open_close_study(
            invalid_path, tmp_path / "invalid-output", invalid_weekdays
        )
    assert not (tmp_path / "invalid-output").exists()
    summary = run_event_open_close_study(protocol_path, tmp_path / "out", protocol)
    assert set(summary["metrics"]) == {"event", "control"}
    assert "screen_passed" in summary
    assert (tmp_path / "out" / "event" / "round_trips.csv").exists()


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("leverage", [1.0, 1.5])
def test_future_bars_cannot_change_prior_results(rule, leverage):
    """Future quote changes preserve earlier equity and orders at either leverage."""
    dates = pd.bdate_range("2018-01-01", "2020-06-30")
    rng = np.random.default_rng(39)
    bars = bars_from_close(
        pd.Series(
            100 * np.exp(rng.normal(0.0002, 0.02, len(dates)).cumsum()), index=dates
        )
    )
    settings = SwingSettings(rule, end="2020-06-30", leverage=leverage)
    first = run_swing(bars, settings)
    bars.loc["2020-02-17":] *= 0.2
    second = run_swing(bars, settings)
    pd.testing.assert_series_equal(
        first.equity.loc[:"2020-02-14"], second.equity.loc[:"2020-02-14"]
    )
    pd.testing.assert_frame_equal(
        first.ledger.loc[first.ledger.date < "2020-02-17"],
        second.ledger.loc[second.ledger.date < "2020-02-17"],
    )


def test_bankruptcy_cannot_disappear_from_returns(flat_bars):
    """A leveraged crash leaves bankruptcy and subsequent zero equity visible."""
    flat_bars.loc["2019-01-07":] = 1.0
    result = run_swing(
        flat_bars,
        SwingSettings(
            "buy_hold", start="2019-01-04", end="2019-01-09", leverage=1.5, cost_bps=0
        ),
    )
    assert result.bankrupt
    assert result.equity.loc["2019-01-07":].eq(0).all()


def test_corporate_split_is_not_mistaken_for_a_crash():
    """Published splits normalize prices while unrelated reference errors fail."""
    dates = pd.bdate_range("2020-01-01", periods=3)
    bars = bars_from_close(pd.Series([200.0, 202.0, 102.0], index=dates))
    reference = pd.DataFrame(
        {
            "Close": [100.0, 101.0, 102.0],
            "Adj Close": [100.0, 101.0, 102.0],
            "Stock Splits": [0.0, 0.0, 2.0],
        },
        index=dates,
    )
    adjusted, info = adjust_etf(bars, reference)
    np.testing.assert_allclose(adjusted.bid_close, [100, 101, 102])
    assert info["split_adjusted_rows"] == 2
    reference.loc[dates[1], "Close"] = 1
    with pytest.raises(ValueError, match="disagreement"):
        adjust_etf(bars, reference)


def test_bad_quotes_fail_closed(flat_bars):
    """A negative opening or closing spread fails bar validation."""
    flat_bars.loc[
        flat_bars.index[-1], ["ask_open", "ask_high", "ask_low", "ask_close"]
    ] = 99
    with pytest.raises(ValueError, match="negative"):
        validate_bars(flat_bars)


def test_monte_carlo_noise_cannot_beat_exact_sign_probability_floor():
    """Estimated block p-values cannot beat the exact sign-test probability floor."""
    check = {
        "status": "evaluated",
        "monte_carlo": {"p_value": 0.0001},
        "block_sign_permutations": {"6": {"p_value": 0.0001, "observations": 10}},
    }
    assert worst_p([check]) == 1 / 1024


def test_atr_and_rsi_are_nan_during_warm_up(flat_bars):
    """ta's 0.0 ATR seed must not read as zero volatility; RSI(2) needs 2 changes."""
    features = indicators(flat_bars)
    assert features.atr.iloc[:13].isna().all()
    assert features.atr.iloc[13:].notna().all()
    assert features.rsi.iloc[:2].isna().all()
    assert features.rsi.iloc[2:].notna().all()
