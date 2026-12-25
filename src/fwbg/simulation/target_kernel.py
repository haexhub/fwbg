"""Win labels for every bar of a frame, both directions, from the trade kernels."""

import numpy as np
from numba import njit, prange

from .numba_core import _simulate_trade_numba, _window_incomplete


@njit(cache=True, parallel=True)
def _compute_targets_kernel(
    opens: np.ndarray,
    closes: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    tp_distances: np.ndarray,
    sl_distances: np.ndarray,
    spread: np.ndarray,
    slippage: np.ndarray,
    max_bars: int,
    timeout_bars: int,
    nan_incomplete: bool = False,
    entry_delay: int = 1,
) -> tuple:
    """
    Berechnet Long/Short Targets und Durations für alle Bars.

    PARALLELISIERT: Nutzt alle verfügbaren CPU-Kerne für 2-4x Speedup.

    Args:
        opens, closes, highs, lows: OHLC-Arrays
        tp_distances: Per-bar TP-Distanzen (Array, len == n)
        sl_distances: Per-bar SL-Distanzen (Array, len == n)
        spread, slippage: Kosten je Signal-Bar (Arrays, len == n)
        nan_incomplete: Wenn True, bekommen Bars NaN statt 0.0 (Verlust), deren
            Trade-Fenster (max_bars bzw. Timeout) ueber das Ende des Arrays
            hinausreicht, ohne dass TP/SL vorher getroffen wurde; ebenso der
            letzte Bar, der keinen Entry hat. Ausgang unbekannt, daher nicht
            als Verlust labeln. Default False (altes Verhalten: 0.0).
        entry_delay: 1 = Entry zum Open des Folgebars, 0 = zum Close des
            Signal-Bars (wie ``simulate_pro_trade``); Exits ab dem Folgebar.

    Returns:
        (targets_long, targets_short, durations_long, durations_short)
    """
    n = len(closes)
    targets_long = np.zeros(n, dtype=np.float64)
    targets_short = np.zeros(n, dtype=np.float64)
    durations_long = np.zeros(n, dtype=np.int64)
    durations_short = np.zeros(n, dtype=np.int64)

    for i in prange(n - 1):
        result_long, exit_long, _, reason_long = _simulate_trade_numba(
            opens,
            closes,
            highs,
            lows,
            i,
            1,
            tp_distances[i],
            sl_distances[i],
            spread[i],
            slippage[i],
            max_bars,
            timeout_bars,
            entry_delay,
        )
        if nan_incomplete and _window_incomplete(
            i + 1, n, max_bars, timeout_bars, reason_long
        ):
            targets_long[i] = np.nan
        elif result_long == 1.0:
            targets_long[i] = 1.0
        durations_long[i] = (exit_long - i) if exit_long >= 0 else max_bars

        result_short, exit_short, _, reason_short = _simulate_trade_numba(
            opens,
            closes,
            highs,
            lows,
            i,
            -1,
            tp_distances[i],
            sl_distances[i],
            spread[i],
            slippage[i],
            max_bars,
            timeout_bars,
            entry_delay,
        )
        if nan_incomplete and _window_incomplete(
            i + 1, n, max_bars, timeout_bars, reason_short
        ):
            targets_short[i] = np.nan
        elif result_short == 1.0:
            targets_short[i] = 1.0
        durations_short[i] = (exit_short - i) if exit_short >= 0 else max_bars

    if nan_incomplete and n > 0:
        targets_long[n - 1] = np.nan
        targets_short[n - 1] = np.nan

    return targets_long, targets_short, durations_long, durations_short


def per_bar(cost: float | np.ndarray, n: int) -> np.ndarray:
    """*cost* as a contiguous float array with one value per signal bar."""
    return np.ascontiguousarray(np.broadcast_to(np.asarray(cost, dtype=np.float64), n))


def compute_targets_numba(
    opens: np.ndarray,
    closes: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    tp_distances: np.ndarray,
    sl_distances: np.ndarray,
    spread: float | np.ndarray,
    slippage: float | np.ndarray,
    max_bars: int,
    timeout_bars: int,
    nan_incomplete: bool = False,
    entry_delay: int = 1,
) -> tuple:
    """:func:`_compute_targets_kernel` with costs given once or per signal bar."""
    n = len(closes)
    return _compute_targets_kernel(
        opens,
        closes,
        highs,
        lows,
        tp_distances,
        sl_distances,
        per_bar(spread, n),
        per_bar(slippage, n),
        max_bars,
        timeout_bars,
        nan_incomplete,
        entry_delay,
    )
