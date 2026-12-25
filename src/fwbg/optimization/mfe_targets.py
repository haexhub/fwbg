"""Regression targets for the MFE model: the best move before the stop is hit."""

import numpy as np
import pandas as pd

from fwbg.core.context import SimulationContext
from fwbg.data.spreads import entry_spreads


def compute_mfe_targets(
    df: pd.DataFrame,
    sl_atr: float,
    max_bars: int = 50,
    spread: float | np.ndarray = 0.0,
    atr_col: str = "_atr",
    timeout_bars: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Maximum Favorable Excursion in ATR multiples per bar.

    For each bar, simulates a hypothetical long and short trade with the
    given SL (in ATR multiples). Tracks the maximum favorable price movement
    before the trade is stopped out or times out. Returns MFE normalized
    by ATR.

    Args:
        df: DataFrame with OHLC and ATR column.
        sl_atr: Stop-loss in ATR multiples.
        max_bars: Maximum trade duration to consider.
        spread: Bid-ask spread, one value or one per signal bar.
        atr_col: Name of ATR column (default "_atr").
        timeout_bars: Optional trade timeout.

    Returns:
        (mfe_long, mfe_short): Arrays of shape (n,) with MFE in ATR multiples.
    """
    if atr_col not in df.columns:
        fallback = "vol_atr" if "vol_atr" in df.columns else None
        if fallback:
            atr_col = fallback
        else:
            raise ValueError(f"ATR column '{atr_col}' not found in DataFrame")

    closes = df["C"].values
    highs = df["H"].values
    lows = df["L"].values
    opens = df["O"].values
    atr = df[atr_col].values.astype(np.float64)
    n = len(df)
    effective_timeout = timeout_bars or max_bars

    mfe_long = np.zeros(n, dtype=np.float64)
    mfe_short = np.zeros(n, dtype=np.float64)

    # Mirror the trade simulator's spread/slippage model so MFE-derived targets
    # use the same effective fill price the live simulator would. Slippage is
    # half the spread (see simulation/trade.py::simulate_pro_trade).
    spreads = np.broadcast_to(np.asarray(spread, dtype=np.float64), n)

    for i in range(n - 1):
        atr_i = atr[i]
        if np.isnan(atr_i) or atr_i <= 0:
            continue

        sl_dist = atr_i * sl_atr
        # entry_delay=1: enter at next bar open
        mid_entry = opens[i + 1] if i + 1 < n else closes[i]

        # Long: pay the ask + slippage on entry; exit at the mark (TP/SL acts
        # as a trigger level on the mid). Spread/slippage are already baked
        # into the effective entry so no extra subtraction at exit.
        cost = spreads[i] * 1.5
        long_entry = mid_entry + cost
        max_favorable = 0.0
        for j in range(i + 1, min(i + 1 + effective_timeout, n)):
            # Stop first: when a bar reaches the stop, its high may have come
            # after the exit, so it does not count (same SL-first convention as
            # the simulation kernels).
            adverse = long_entry - lows[j]
            if adverse >= sl_dist:
                break
            favorable = highs[j] - long_entry
            if favorable > max_favorable:
                max_favorable = favorable
        mfe_long[i] = max_favorable / atr_i

        # Short: sell the bid - slippage on entry.
        short_entry = mid_entry - cost
        max_favorable = 0.0
        for j in range(i + 1, min(i + 1 + effective_timeout, n)):
            adverse = highs[j] - short_entry
            if adverse >= sl_dist:
                break
            favorable = short_entry - lows[j]
            if favorable > max_favorable:
                max_favorable = favorable
        mfe_short[i] = max_favorable / atr_i

    return mfe_long, mfe_short


def training_mfe_targets(
    ctx: SimulationContext, df: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Long and short targets of *df* for the first stop variant, at the run's costs."""
    return compute_mfe_targets(
        df,
        sl_atr=ctx.model_hyperparameters.get("sl_variants", [2.0])[0],
        max_bars=ctx.max_trade_bars or 50,
        spread=entry_spreads(ctx, df),
    )
