from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fwbg.core import get_exit_strategy


@pytest.mark.parametrize(("stop_multiplier", "expected_stop"), [(1.0, 2.0), (1.5, 3.0)])
def test_structural_stop_can_scale_without_moving_fixed_range_target(
    stop_multiplier, expected_stop
):
    strategy = get_exit_strategy("structural_rr")()
    prices = pd.DataFrame(
        {
            "range_stop_long": [2.0],
            "range_stop_short": [np.nan],
        }
    )
    context = SimpleNamespace(
        spread=0.01,
        exit_params={
            "sl_dist_column_long": "range_stop_long",
            "sl_dist_column_short": "range_stop_short",
            "min_sl_pips": 5,
            "min_tp_pips": 10,
            "stop_multiplier": stop_multiplier,
            "target_multiplier": 1.5,
        },
    )

    targets, stops = strategy.resolve_distances(prices, 1.5, 0.0, context)

    assert targets == pytest.approx([3.0])
    assert stops == pytest.approx([expected_stop])


def test_structural_rr_keeps_r_multiple_target_scaled_with_stop_by_default():
    strategy = get_exit_strategy("structural_rr")()
    prices = pd.DataFrame({"range_stop_long": [2.0], "range_stop_short": [np.nan]})
    context = SimpleNamespace(
        spread=0.01,
        exit_params={
            "sl_dist_column_long": "range_stop_long",
            "sl_dist_column_short": "range_stop_short",
            "stop_multiplier": 1.5,
        },
    )

    targets, stops = strategy.resolve_distances(prices, 1.5, 0.0, context)

    assert targets == pytest.approx([4.5])
    assert stops == pytest.approx([3.0])


def test_structural_rr_reapplies_minimum_stop_after_scaling():
    strategy = get_exit_strategy("structural_rr")()
    prices = pd.DataFrame({"range_stop_long": [0.03], "range_stop_short": [np.nan]})
    context = SimpleNamespace(
        spread=0.01,
        exit_params={
            "sl_dist_column_long": "range_stop_long",
            "sl_dist_column_short": "range_stop_short",
            "min_sl_pips": 5,
            "min_tp_pips": 1,
            "stop_multiplier": 0.5,
            "target_multiplier": 1.5,
        },
    )

    targets, stops = strategy.resolve_distances(prices, 1.0, 0.0, context)

    assert stops == pytest.approx([0.05])
    assert targets == pytest.approx([0.075])


def test_compute_targets_reads_custom_distances_from_grid_params_extra(monkeypatch):
    from fwbg.plugins import import_plugin_module

    module = import_plugin_module("fwbg-core", "exit_strategies", "structural_rr")
    strategy = get_exit_strategy("structural_rr")()
    prices = pd.DataFrame(
        {
            "O": [1.0],
            "H": [1.1],
            "L": [0.9],
            "C": [1.0],
            "range_long": [0.02],
            "range_short": [np.nan],
        }
    )
    context = SimpleNamespace(spread=0.0001, exit_params={}, max_trade_bars=0)
    captured = {}

    def fake_kernel(opn, cls, high, low, targets, stops, *args, **kwargs):
        captured["targets"] = targets.copy()
        captured["stops"] = stops.copy()
        captured["timeout_bars"] = args[3]
        return np.zeros(1), np.zeros(1)

    monkeypatch.setattr(module, "compute_targets_numba", fake_kernel)
    params = SimpleNamespace(
        tp_value=1.0,
        timeout_bars=20,
        extra={
            "sl_dist_column_long": "range_long",
            "sl_dist_column_short": "range_short",
            "stop_multiplier": 1.5,
            "target_multiplier": 2.0,
            "timeout_bars": 10,
        },
    )

    strategy.compute_targets(prices, context, params=params)

    assert captured["stops"] == pytest.approx([0.03])
    assert captured["targets"] == pytest.approx([0.04])
    assert captured["timeout_bars"] == 20


def test_grid_r_multiple_matches_trade_distance_resolution(monkeypatch):
    from fwbg.plugins import import_plugin_module

    module = import_plugin_module("fwbg-core", "exit_strategies", "structural_rr")
    strategy = get_exit_strategy("structural_rr")()
    prices = pd.DataFrame(
        {
            "O": [1.0],
            "H": [1.1],
            "L": [0.9],
            "C": [1.0],
            "range_long": [2.0],
            "range_short": [np.nan],
        }
    )
    context = SimpleNamespace(
        spread=0.0001,
        exit_params={
            "r_multiple": 2.0,
            "sl_dist_column_long": "range_long",
            "sl_dist_column_short": "range_short",
        },
        max_trade_bars=0,
    )
    captured = {}

    def fake_kernel(opn, cls, high, low, targets, stops, *args, **kwargs):
        captured["targets"] = targets.copy()
        return np.zeros(1), np.zeros(1)

    monkeypatch.setattr(module, "compute_targets_numba", fake_kernel)
    params = SimpleNamespace(
        tp_value=1.0,
        timeout_bars=None,
        extra={
            "r_multiple": 2.0,
            "sl_dist_column_long": "range_long",
            "sl_dist_column_short": "range_short",
        },
    )

    strategy.compute_targets(prices, context, params=params)
    resolved_targets, _ = strategy.resolve_distances(prices, 1.0, 0.0, context)

    assert captured["targets"] == pytest.approx([2.0])
    assert resolved_targets == pytest.approx([2.0])


@pytest.mark.parametrize("stop_multiplier", [0, -1, np.inf, np.nan])
def test_structural_rr_rejects_invalid_stop_multiplier(stop_multiplier):
    strategy = get_exit_strategy("structural_rr")()
    prices = pd.DataFrame({"range_stop_long": [2.0], "range_stop_short": [np.nan]})
    context = SimpleNamespace(
        spread=0.01,
        exit_params={
            "sl_dist_column_long": "range_stop_long",
            "sl_dist_column_short": "range_stop_short",
            "stop_multiplier": stop_multiplier,
            "target_multiplier": 1.5,
        },
    )

    with pytest.raises(ValueError, match="stop_multiplier"):
        strategy.resolve_distances(prices, 1.5, 0.0, context)
