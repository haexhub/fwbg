"""Each trade pays the spread measured for the hour it is filled in."""

import numpy as np
import pandas as pd
import pytest

from fwbg.core import GridParams, get_exit_strategy
from fwbg.core.config import StrategyConfig
from fwbg.core.context import SimulationContext
from fwbg.data.assets import AssetConfig
from fwbg.data.spreads import SpreadProfile, entry_spreads, measure_spread_profile
from fwbg.optimization.targets import compute_mfe_targets, simulate_trades
from fwbg.simulation import compute_targets_numba

FLAT = 1.0
CHEAP, DEAR = 0.2, 6.0
CHEAP_HOUR = 10  # New York


def _profile():
    hours = tuple(CHEAP if hour == CHEAP_HOUR else DEAR for hour in range(24))
    return SpreadProfile({2024: hours}, {2024: DEAR})


def _ctx(profile, **fields):
    return SimulationContext(
        symbol="TEST",
        asset_class="index",
        spread=FLAT,
        point=0.1,
        spread_profile=profile,
        **fields,
    )


def _frame(n=48):
    """A steady rise of 1 per hour from 00:00 UTC in January (19:00 New York)."""
    closes = 100.0 + np.arange(n, dtype=float)
    frame = {
        "O": closes - 1.0,
        "H": closes + 0.1,
        "L": closes - 1.1,
        "C": closes,
        "_atr": 1.0,
    }
    return pd.DataFrame(frame, index=pd.date_range("2024-01-09", periods=n, freq="h"))


def test_the_fill_bar_decides_and_the_last_bar_uses_its_own_time():
    df = _frame(16)  # last bar 15:00 UTC = 10:00 New York
    spreads = entry_spreads(_ctx(_profile()), df)
    assert np.flatnonzero(spreads == CHEAP).tolist() == [14, 15]
    assert (np.delete(spreads, [14, 15]) == DEAR).all()


def test_a_close_entry_before_a_gap_pays_the_spread_of_its_own_bar():
    # The bar from 10:00 to 11:00 New York is followed by a break until 13:00.
    df = _frame(24).drop(pd.date_range("2024-01-09 16:00", periods=2, freq="h"))
    before_break = pd.Timestamp("2024-01-09 15:00")
    close_entry = entry_spreads(_ctx(_profile()), df, entry_delay=0)
    next_open = entry_spreads(_ctx(_profile()), df, entry_delay=1)
    assert close_entry[df.index == before_break] == CHEAP
    assert next_open[df.index == before_break] == DEAR


def test_close_entries_on_long_bars_find_a_measured_hour():
    # Four-hour bars open at 03:00, 07:00, 11:00, ... New York in winter, so no
    # spread is known for the hour before each close.
    times = pd.date_range("2024-01-09", periods=6 * 30, freq="4h")
    hour = times.tz_localize("UTC").tz_convert("America/New_York").hour
    profile = measure_spread_profile(times, np.where(hour == 11, CHEAP, DEAR))
    df = _frame(24).iloc[::4]
    spreads = entry_spreads(_ctx(profile), df, entry_delay=0)
    assert df.index[spreads == CHEAP].tolist() == [pd.Timestamp("2024-01-09 12:00")]


@pytest.mark.parametrize("entry_delay", [0, 1])
def test_labels_accept_both_entry_modes(entry_delay):
    ctx = _ctx(_profile(), exit_params={"entry_delay": entry_delay})
    params = GridParams(tp_value=3.0, sl_value=3.0)
    longs, _ = get_exit_strategy("fixed")().compute_targets(_frame(), ctx, params)
    assert np.flatnonzero(longs == 1.0).tolist() == [14, 38]


def test_without_a_profile_every_bar_pays_the_fixed_spread():
    assert entry_spreads(_ctx(None), _frame(5)).tolist() == [FLAT] * 5
    assert entry_spreads(_ctx(_profile()), _frame(0)).tolist() == []


def test_cost_multiplier_scales_the_profile():
    asset = AssetConfig("TEST", "INDEX", 0.1, FLAT, [], spread_profile=_profile())
    ctx = SimulationContext.create(asset, StrategyConfig(cost_multiplier=2.0))
    assert ctx.spread == 2 * FLAT
    assert ctx.spread_profile.all_hours == {2024: 2 * DEAR}


def test_simulated_trades_pay_the_spread_of_their_entry_hour():
    df = _frame()
    df["_regime"] = 7
    signal = np.zeros(len(df))
    signal[[4, 14]] = 1.0
    result = simulate_trades(
        df,
        probs_long=np.column_stack([1.0 - signal, signal]),
        probs_short=None,
        long_win_idx=1,
        short_win_idx=None,
        ct_long=0.5,
        ct_short=0.5,
        tp=5.0,
        sl=5.0,
        ctx=_ctx(_profile(), exit_strategy="fixed"),
        return_detailed=True,
    )
    entries = [trade["entry_price"] for trade in result["trades_detailed"]]
    opens = df["O"].to_numpy()
    assert entries == pytest.approx([opens[5] + 1.5 * DEAR, opens[15] + 1.5 * CHEAP])


def test_fixed_exit_labels_pay_the_spread_of_each_bar():
    # Target and stop are 3 wide. A dear entry sits 9 above the market, so its stop
    # is hit at once; a cheap one reaches the target.
    df = _frame()
    strategy = get_exit_strategy("fixed")()
    params = GridParams(tp_value=3.0, sl_value=3.0)
    longs, _ = strategy.compute_targets(df, _ctx(_profile()), params)
    assert np.flatnonzero(longs == 1.0).tolist() == [14, 38]
    fixed, _ = strategy.compute_targets(df, _ctx(None), params)
    assert np.nansum(fixed) > 30


def test_scalar_and_constant_array_costs_give_the_same_labels():
    rng = np.random.default_rng(3)
    closes = 100 + rng.normal(size=400).cumsum()
    ohlc = (closes, closes, closes + 0.5, closes - 0.5)
    distances = np.full(400, 2.0)
    scalar = compute_targets_numba(*ohlc, distances, distances, 0.3, 0.15, 50, 0)
    array = compute_targets_numba(
        *ohlc, distances, distances, np.full(400, 0.3), np.full(400, 0.15), 50, 0
    )
    for one, other in zip(scalar, array, strict=True):
        np.testing.assert_array_equal(one, other)


def test_mfe_targets_accept_one_spread_per_bar():
    df = _frame()
    spreads = entry_spreads(_ctx(_profile()), df)
    mixed, _ = compute_mfe_targets(df, sl_atr=20.0, max_bars=10, spread=spreads)
    cheap, _ = compute_mfe_targets(df, sl_atr=20.0, max_bars=10, spread=CHEAP)
    dear, _ = compute_mfe_targets(df, sl_atr=20.0, max_bars=10, spread=DEAR)
    assert mixed[14] == cheap[14] > dear[14]
    assert mixed[4] == dear[4] < cheap[4]
