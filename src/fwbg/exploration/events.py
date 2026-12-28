"""Descriptive event windows. All distances use volatility known at the decision."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from fwbg.exploration.mfe_mae import compute_mfe_mae
from fwbg.simulation.numba_core import _entry_levels, _simulate_trade_numba


@dataclass(frozen=True)
class EventStudy:
    lookback: int
    near_atr: float = 0.1
    stop_atr: float | None = None
    target_atr: float | None = None
    reentry_after_stop: bool = False

    def __post_init__(self):
        if self.lookback < 1 or not isfinite(self.near_atr) or self.near_atr < 0:
            raise ValueError(
                "use a positive lookback and a finite nonnegative near distance"
            )
        if self.stop_atr is not None or self.target_atr is not None:
            for value in (self.stop_atr, self.target_atr):
                if value is None or not isfinite(value) or value <= 0:
                    raise ValueError("stop and target must both be finite and positive")
        if self.reentry_after_stop and self.stop_atr is None:
            raise ValueError(
                "stop-and-re-entry study requires stop and target distances"
            )


def measure_events(
    study: EventStudy,
    horizon: int,
    opens: NDArray[np.float64],
    highs: NDArray[np.float64],
    lows: NDArray[np.float64],
    closes: NDArray[np.float64],
    atr: NDArray[np.float64],
) -> dict[str, dict[str, dict[str, float | int | None]]]:
    """Only sample decisions with a complete prior range and forward window."""
    if horizon < 1:
        raise ValueError("event horizon must be positive")
    # An oversized window has no observations. Avoid scanning every suffix.
    n = len(closes)
    lookback = min(study.lookback, n)
    horizon = min(horizon, n)
    indices = np.arange(lookback, n - horizon)
    indices = indices[np.isfinite(atr[indices]) & (atr[indices] > 0)]
    groups = {}
    excursions = compute_mfe_mae(opens, highs, lows, horizon if indices.size else 1)
    scale = atr[indices]
    move = (closes[indices + horizon] - opens[indices + 1]) / scale
    for name, direction, prices, offset in (
        ("long", 1, highs, 0),
        ("short", -1, lows, 2),
    ):
        prior = pd.Series(prices * direction).rolling(lookback).max().shift(1)
        # Compare in price space to keep the inclusive decimal boundary.
        price = direction * closes[indices]
        level = prior.to_numpy()[indices]
        masks = {
            "reference": np.ones(len(indices), dtype=bool),
            "breakout": price > level,
            "near": (price <= level) & (price >= level - study.near_atr * scale),
        }
        values = {
            "move": move * direction,
            "mfe": excursions[offset][indices] / scale,
            "mae": excursions[offset + 1][indices] / scale,
        }
        stats = {}
        for label, mask in masks.items():
            count = int(mask.sum())
            row: dict[str, float | int | None] = {"count": count}
            for key, series in values.items():
                row[key] = float(series[mask].mean()) if count else None
            stats[label] = row
            mean, reference = row["move"], stats["reference"]["move"]
            row["excess"] = (
                mean - reference if mean is not None and reference is not None else None
            )
        if study.stop_atr is not None:
            stats["stops"] = _after_stop(
                study,
                indices[masks["breakout"]],
                horizon,
                direction,
                opens,
                highs,
                lows,
                closes,
                atr,
            )
            if study.reentry_after_stop:
                stats["reentry"] = _reentry_after_stop(
                    study,
                    indices[masks["breakout"]],
                    horizon,
                    direction,
                    opens,
                    highs,
                    lows,
                    closes,
                    atr,
                )
        groups[name] = stats
    return groups


def _after_stop(study, indices, horizon, direction, opens, highs, lows, closes, atr):
    """Run the standard fixed-barrier kernel on breakouts only, without trading costs."""
    stopped = observable = recovered = reached = 0
    overshoots = []
    for i in indices:
        tp = study.target_atr * atr[i]
        sl = study.stop_atr * atr[i]
        _, exit_idx, _, reason = _simulate_trade_numba(
            opens, closes, highs, lows, i, direction, tp, sl, 0.0, 0.0, horizon, 0
        )
        if reason != 1:
            continue
        stopped += 1
        entry, target, stop = _entry_levels(direction, opens[i + 1], 0.0, 0.0, tp, sl)
        worst = lows[exit_idx] if direction == 1 else highs[exit_idx]
        overshoots.append(direction * (stop - worst) / atr[i])
        if exit_idx == i + horizon:
            continue
        # The exit candle cannot establish which extreme came after the stop.
        observable += 1
        later = slice(exit_idx + 1, i + horizon + 1)
        best = highs[later].max() if direction == 1 else lows[later].min()
        recovered += int(direction * (best - entry) >= 0)
        reached += int(direction * (best - target) >= 0)
    return {
        "stopped": stopped,
        "observable": observable,
        "later_entry": recovered,
        "later_target": reached,
        "mean_stop_bar_overshoot_atr": float(np.mean(overshoots)) if stopped else None,
    }


def _reentry_after_stop(
    study, indices, horizon, direction, opens, highs, lows, closes, atr
):
    """Simulate one next-open re-entry after a stopped breakout recovers its fill."""
    initial_stops = reentry_signals = target = second_stop = unresolved = 0
    for i in indices:
        tp = study.target_atr * atr[i]
        sl = study.stop_atr * atr[i]
        _, exit_idx, _, reason = _simulate_trade_numba(
            opens, closes, highs, lows, i, direction, tp, sl, 0.0, 0.0, horizon, 0
        )
        if reason != 1:
            continue
        initial_stops += 1
        initial_entry = opens[i + 1]
        last_bar = min(i + horizon, len(closes) - 1)
        signal_idx = next(
            (
                j
                for j in range(exit_idx + 1, last_bar)
                if direction * (closes[j] - initial_entry) >= 0
            ),
            None,
        )
        if signal_idx is None:
            continue
        reentry_signals += 1
        remaining_bars = last_bar - signal_idx
        _, _, _, reentry_reason = _simulate_trade_numba(
            opens,
            closes,
            highs,
            lows,
            signal_idx,
            direction,
            tp,
            sl,
            0.0,
            0.0,
            remaining_bars,
            0,
        )
        if reentry_reason == 0:
            target += 1
        elif reentry_reason == 1:
            second_stop += 1
        else:
            unresolved += 1
    return {
        "initial_stops": initial_stops,
        "reentry_signals": reentry_signals,
        "target": target,
        "second_stop": second_stop,
        "unresolved": unresolved,
        "target_rate": target / reentry_signals if reentry_signals else None,
    }
