"""Target or stop first after an event, for the trade and its reverse."""

import numpy as np
from numpy.typing import NDArray

from fwbg.simulation.numba_core import _simulate_trade_numba

FloatArray = NDArray[np.float64]


def first_touch(
    arrays: list[FloatArray],
    bar: int,
    side: int,
    target: float,
    risk: float,
    horizon: int,
) -> tuple[dict, int]:
    """Target or stop first, without costs, for the trade and its reverse from
    the same open, and the bar at which the trade itself is over."""
    row, over = {"even_rate": risk / (risk + target)}, bar + horizon
    for name, direction in (("break", side), ("reverse", -side)):
        _, exit_bar, _, reason = _simulate_trade_numba(
            *arrays, bar, direction, target, risk, 0.0, 0.0, horizon, 0
        )
        row[f"{name}_target"] = reason == 0
        row[f"{name}_stop"] = reason == 1
        if name == "break" and reason >= 0:
            over = exit_bar
    return row, over
