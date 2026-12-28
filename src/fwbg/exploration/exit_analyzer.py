"""MFE/MAE Exit Analyzer — Orchestration, Grid Suggestion, Output.

Analyzes an asset's price data to determine optimal TP/SL ranges via
Maximum Favorable/Adverse Excursion analysis.
"""

import json
import os
from dataclasses import asdict
from datetime import datetime, timezone

import numpy as np
from tabulate import tabulate

from fwbg.data.loader import load_data_aligned
from fwbg.exploration.events import EventStudy, measure_events
from fwbg.exploration.mfe_mae import compute_capture_rates, compute_mfe_mae

_PERCENTILES = [10, 25, 50, 60, 75, 85, 90, 95]
_SCAN_RANGE = np.round(np.arange(0.2, 4.1, 0.1), 1)


def analyze_asset(
    data_file,
    exit_strategy="atr_based",
    exit_params=None,
    max_bars=48,
    start_date=None,
    end_date=None,
    *,
    event_study: EventStudy | None = None,
):
    """Run full MFE/MAE analysis on a single asset.

    The data is loaded and restricted to ``[start_date, end_date)`` exactly as a
    backtest run loads it. Returns a dict with mfe_mae stats, capture_matrix,
    and suggested_grid.
    """
    if exit_params is None:
        exit_params = {"atr_period": 14}

    df = load_data_aligned(
        data_file,
        require_ohlc=event_study is not None,
        start_date=start_date,
        end_date=end_date,
    )
    if df is None:
        raise ValueError(f"cannot load {data_file}")
    if df.empty:
        raise ValueError(
            f"{data_file} has no data in the window {start_date}..{end_date}"
        )
    open_ = df["O"].values.astype(np.float64)
    high = df["H"].values.astype(np.float64)
    low = df["L"].values.astype(np.float64)
    close = df["C"].values.astype(np.float64)

    if event_study is not None:
        if not all(np.isfinite(series).all() for series in (open_, high, low, close)):
            raise ValueError("event analysis requires finite OHLC prices")
        if (high < np.maximum(open_, close)).any() or (
            low > np.minimum(open_, close)
        ).any():
            raise ValueError("open and close must lie inside the bar range")
        if not df.index.is_monotonic_increasing or not df.index.is_unique:
            raise ValueError("event analysis requires unique ordered timestamps")
        return {
            "analysis": "range_breakout",
            "data_file": os.path.basename(data_file),
            "window": {"start": start_date, "end": end_date},
            "event": asdict(event_study),
            "max_bars_forward": max_bars,
            "atr_period": 14,
            "notice": "Descriptive ATR units, overlapping windows, no trading costs or P&L.",
            "groups": measure_events(
                event_study,
                max_bars,
                open_,
                high,
                low,
                close,
                _compute_atr(high, low, close, 14),
            ),
        }

    atr_period = exit_params.get("atr_period", 14)
    atr = _compute_atr(high, low, close, atr_period)

    # --- MFE/MAE ---
    mfe_l, mae_l, mfe_s, mae_s = compute_mfe_mae(open_, high, low, max_bars)

    # Normalize by ATR (skip bars with ATR=0 or NaN MFE)
    valid = np.isfinite(mfe_l) & (atr > 0)
    mfe_l_norm = mfe_l[valid] / atr[valid]
    mae_l_norm = mae_l[valid] / atr[valid]
    mfe_s_norm = mfe_s[valid] / atr[valid]
    mae_s_norm = mae_s[valid] / atr[valid]

    mfe_mae = {
        "long": {
            "mfe_percentiles": _compute_percentiles(mfe_l_norm),
            "mae_percentiles": _compute_percentiles(mae_l_norm),
        },
        "short": {
            "mfe_percentiles": _compute_percentiles(mfe_s_norm),
            "mae_percentiles": _compute_percentiles(mae_s_norm),
        },
    }

    # --- Capture Rates ---
    tp_scan = _SCAN_RANGE.copy()
    sl_scan = _SCAN_RANGE.copy()
    wr_long, wr_short, trade_counts = compute_capture_rates(
        open_, high, low, atr, tp_scan, sl_scan, max_bars
    )
    capture_matrix = _build_capture_matrix(
        wr_long, wr_short, trade_counts, tp_scan, sl_scan
    )

    # --- Grid Suggestion ---
    suggested_grid = _suggest_grid(
        mfe_mae["long"]["mfe_percentiles"],
        mfe_mae["short"]["mfe_percentiles"],
        mfe_mae["long"]["mae_percentiles"],
        mfe_mae["short"]["mae_percentiles"],
    )

    # --- Metadata ---
    basename = os.path.basename(data_file).replace(".csv", "")
    parts = basename.rsplit("_", 1)
    symbol = parts[0] if len(parts) > 1 else basename
    timeframe = parts[1] if len(parts) > 1 else "UNKNOWN"

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "data_file": os.path.basename(data_file),
        "bars_analyzed": int(np.sum(valid)),
        "max_bars_forward": max_bars,
        "window": {"start": start_date, "end": end_date},
        "exit_strategy": exit_strategy,
        "exit_params": exit_params,
        "analyzed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mfe_mae": mfe_mae,
        "capture_matrix": capture_matrix,
        "suggested_grid": suggested_grid,
    }


def format_terminal_output(result):
    """Format analysis result as readable terminal output."""
    lines = []

    if result.get("analysis") == "range_breakout":
        lines.append(result["notice"])
        for direction, groups in result["groups"].items():
            lines.append(direction)
            rows = [
                [
                    label,
                    row["count"],
                    row["move"],
                    row["excess"],
                    row["mfe"],
                    row["mae"],
                ]
                for label, row in groups.items()
                if label not in {"stops", "reentry"}
            ]
            lines.append(
                tabulate(
                    rows,
                    headers=["Group", "N", "Move", "vs all", "MFE", "MAE"],
                    floatfmt=".4f",
                    missingval="-",
                )
            )
            if "stops" in groups:
                lines.append("Breakout stops " + json.dumps(groups["stops"]))
            if "reentry" in groups:
                lines.append(
                    "One-shot post-stop re-entry " + json.dumps(groups["reentry"])
                )
        return "\n".join(lines)

    # MFE/MAE Percentile Table
    for direction in ("long", "short"):
        data = result["mfe_mae"][direction]
        rows = []
        for p in _PERCENTILES:
            sp = str(p)
            rows.append(
                [
                    f"P{p}",
                    f"{data['mfe_percentiles'].get(sp, 0):.2f}",
                    f"{data['mae_percentiles'].get(sp, 0):.2f}",
                ]
            )
        lines.append(f"\n  MFE/MAE Percentiles ({direction.upper()}) [ATR multiples]")
        lines.append(
            tabulate(rows, headers=["Percentile", "MFE", "MAE"], tablefmt="simple")
        )

    # Top Capture Matrix entries
    matrix = result["capture_matrix"][:15]
    if matrix:
        rows = []
        for entry in matrix:
            rows.append(
                [
                    f"{entry['tp']:.1f}",
                    f"{entry['sl']:.1f}",
                    f"{entry['rrr']:.2f}",
                    f"{entry['win_rate_long']:.1%}",
                    f"{entry['win_rate_short']:.1%}",
                    f"{entry['edge_long']:+.3f}",
                    f"{entry['edge_short']:+.3f}",
                ]
            )
        lines.append("\n  Top TP/SL Combinations (by long edge)")
        lines.append(
            tabulate(
                rows,
                headers=["TP", "SL", "RRR", "WR Long", "WR Short", "Edge L", "Edge S"],
                tablefmt="simple",
            )
        )

    # Suggested Grid
    grid = result["suggested_grid"]
    lines.append("\n  Suggested Grid:")
    lines.append(f"    TP: {grid['tp']}")
    lines.append(f"    SL: {grid['sl']}")
    lines.append(f"    Reasoning: {grid['reasoning']}")

    return "\n".join(lines)


def write_json(result, output_path):
    """Write result dict to JSON file."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, default=_json_default)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _compute_atr(high, low, close, period):
    """Compute ATR via exponential moving average of True Range."""
    n = len(high)
    tr = np.empty(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )

    # Warm-up bars (the first period - 1) stay NaN: back-filling them with the first
    # valid ATR would hand them a value computed from the bars that follow.
    atr = np.full(n, np.nan)
    if n < period:
        return atr
    atr[period - 1] = np.mean(tr[:period])
    alpha = 2.0 / (period + 1)
    for i in range(period, n):
        atr[i] = alpha * tr[i] + (1 - alpha) * atr[i - 1]

    return atr


def _compute_percentiles(values):
    """Compute percentiles, return as {str_pct: float} dict."""
    if len(values) == 0:
        return {str(p): 0.0 for p in _PERCENTILES}
    return {str(p): round(float(np.percentile(values, p)), 4) for p in _PERCENTILES}


def _build_capture_matrix(wr_long, wr_short, trade_counts, tp_vals, sl_vals):
    """Build sorted capture matrix from grid results."""
    entries = []
    for ti, tp in enumerate(tp_vals):
        for si, sl in enumerate(sl_vals):
            if trade_counts[ti, si] == 0:
                continue
            rrr = tp / sl if sl > 0 else 0
            wl = wr_long[ti, si]
            ws = wr_short[ti, si]
            # Edge = E[PnL] per trade in ATR units: WR*TP - (1-WR)*SL
            edge_l = wl * tp - (1 - wl) * sl
            edge_s = ws * tp - (1 - ws) * sl
            entries.append(
                {
                    "tp": round(float(tp), 1),
                    "sl": round(float(sl), 1),
                    "rrr": round(rrr, 2),
                    "win_rate_long": round(float(wl), 4),
                    "win_rate_short": round(float(ws), 4),
                    "edge_long": round(float(edge_l), 4),
                    "edge_short": round(float(edge_s), 4),
                    "resolved_trades": int(trade_counts[ti, si]),
                }
            )

    entries.sort(key=lambda e: e["edge_long"], reverse=True)
    return entries


def _suggest_grid(mfe_pct_long, mfe_pct_short, mae_pct_long, mae_pct_short):
    """Derive TP/SL grid suggestion from MFE/MAE percentiles."""
    # TP candidates from MFE: P50, P60, P75 (catch 50-75% of favorable moves)
    tp_candidates = set()
    for pct in mfe_pct_long, mfe_pct_short:
        for key in ("50", "60", "75"):
            val = pct.get(key, 0)
            if val > 0:
                tp_candidates.add(round(val, 1))

    # SL candidates from MAE: P75, P85, P90 (protect from 75-90% of adverse moves)
    sl_candidates = set()
    for pct in mae_pct_long, mae_pct_short:
        for key in ("75", "85", "90"):
            val = pct.get(key, 0)
            if val > 0:
                sl_candidates.add(round(val, 1))

    tp_sorted = sorted(tp_candidates)
    sl_sorted = sorted(sl_candidates)

    # Ensure at least 2 values per dimension
    if len(tp_sorted) < 2:
        tp_sorted = [0.5, 1.0, 1.5]
    if len(sl_sorted) < 2:
        sl_sorted = [0.8, 1.0, 1.5]

    # Limit to 4 values max
    tp_sorted = tp_sorted[:4]
    sl_sorted = sl_sorted[:4]

    mfe_p50_l = mfe_pct_long.get("50", 0)
    mfe_p75_l = mfe_pct_long.get("75", 0)
    mae_p75_l = mae_pct_long.get("75", 0)
    mae_p90_l = mae_pct_long.get("90", 0)

    reasoning = (
        f"MFE P50={mfe_p50_l:.2f}, P75={mfe_p75_l:.2f} -> TP range {tp_sorted[0]}-{tp_sorted[-1]}. "
        f"MAE P75={mae_p75_l:.2f}, P90={mae_p90_l:.2f} -> SL range {sl_sorted[0]}-{sl_sorted[-1]}"
    )

    return {
        "tp": tp_sorted,
        "sl": sl_sorted,
        "reasoning": reasoning,
    }


def _json_default(obj):
    """JSON serializer for numpy types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
