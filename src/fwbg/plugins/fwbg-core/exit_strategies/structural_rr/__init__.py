"""
Structural R:R Exit Strategy.

Uses a pre-computed structural stop-loss distance from an indicator column
and derives take-profit as a fixed multiple of that distance (R:R).

Designed to work with the pullback_momentum indicator, which outputs:
  tpm_sl_dist_long  — SL distance at long entry bars (entry − pullback_low + ATR buffer)
  tpm_sl_dist_short — SL distance at short entry bars (pullback_high − entry + ATR buffer)

TP = SL × r_multiple  (default: 2.0, i.e. 2R)

The r_multiple is the primary optimization parameter and maps to `tp_value` in
the grid system (set "tp": <value> in the exit strategy config params).
"""

from math import isfinite
from typing import Tuple, TYPE_CHECKING

import numpy as np
import pandas as pd

from fwbg_sdk import BaseExitStrategy, register_exit_strategy
from fwbg.data.spreads import entry_spreads
from fwbg.simulation import compute_targets_numba
from fwbg.simulation.trade import resolve_entry_delay

if TYPE_CHECKING:
    from fwbg.core.context import SimulationContext


@register_exit_strategy("structural_rr")
class StructuralRRExitStrategy(BaseExitStrategy):
    """
    Exit strategy with structural SL (from indicator column) and fixed R:R TP.

    Stop-loss distance is read from pre-computed indicator columns.
    Take-profit = SL distance × r_multiple.
    """

    def _build_sl_tp_arrays(
        self,
        df: pd.DataFrame,
        sl_col_long: str,
        sl_col_short: str,
        min_sl_distance: float,
        r_multiple: float,
        min_tp_distance: float,
        stop_multiplier: float = 1.0,
        target_multiplier: float | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Merge long/short SL columns into per-bar arrays and derive TP.

        Long and short entries fire at different bars, so we merge both columns:
        at long-entry bars sl_col_long is set (sl_col_short is NaN), and vice versa.
        Prefer long SL when both are set (shouldn't happen in normal operation).
        """
        n = len(df)
        sl_long_raw = (
            df[sl_col_long].to_numpy(dtype=np.float64, copy=False)
            if sl_col_long in df.columns
            else np.full(n, np.nan)
        )
        sl_short_raw = (
            df[sl_col_short].to_numpy(dtype=np.float64, copy=False)
            if sl_col_short in df.columns
            else np.full(n, np.nan)
        )

        sl_dist = np.where(~np.isnan(sl_long_raw), sl_long_raw, sl_short_raw)
        if not isfinite(stop_multiplier) or stop_multiplier <= 0:
            raise ValueError("stop_multiplier must be positive and finite")
        if not isfinite(r_multiple) or r_multiple <= 0:
            raise ValueError("r_multiple must be positive and finite")
        if target_multiplier is not None and (
            not isfinite(target_multiplier) or target_multiplier <= 0
        ):
            raise ValueError("target_multiplier must be positive and finite")
        sl_dist = np.maximum(
            np.nan_to_num(sl_dist, nan=min_sl_distance), min_sl_distance
        )
        base_dist = sl_dist
        sl_dist = np.maximum(base_dist * stop_multiplier, min_sl_distance)
        tp_dist = (
            sl_dist * r_multiple
            if target_multiplier is None
            else base_dist * target_multiplier
        )
        tp_dist = np.maximum(tp_dist, min_tp_distance)
        return tp_dist, sl_dist

    def compute_targets(
        self,
        df: pd.DataFrame,
        ctx: "SimulationContext",
        params=None,
        return_durations: bool = False,
        **kwargs,
    ) -> Tuple[np.ndarray, np.ndarray]:
        # --- Parameter resolution: grid params override kwargs ---
        grid_extra = getattr(params, "extra", None) if params is not None else None
        resolved = {**(grid_extra or {}), **kwargs}
        r_multiple = 2.0
        timeout_bars = None

        if params is not None:
            if hasattr(params, "tp_value") and params.tp_value is not None:
                r_multiple = float(params.tp_value)
            timeout_bars = getattr(params, "timeout_bars", None)

        if params is None or getattr(params, "tp_value", None) is None:
            r_multiple = float(resolved.get("r_multiple", r_multiple))
        if "r_multiple" in kwargs:
            r_multiple = float(kwargs["r_multiple"])
        timeout_bars = resolved.get("timeout_bars", timeout_bars)
        stop_multiplier = float(resolved.get("stop_multiplier", 1.0))
        target_multiplier = resolved.get("target_multiplier")
        if target_multiplier is not None:
            target_multiplier = float(target_multiplier)

        sl_col_long = resolved.get("sl_dist_column_long", "tpm_sl_dist_long")
        sl_col_short = resolved.get("sl_dist_column_short", "tpm_sl_dist_short")
        min_sl_distance = ctx.spread * int(resolved.get("min_sl_pips", 5))
        min_tp_distance = ctx.spread * int(resolved.get("min_tp_pips", 10))

        tp_dist_arr, sl_dist_arr = self._build_sl_tp_arrays(
            df,
            sl_col_long,
            sl_col_short,
            min_sl_distance,
            r_multiple,
            min_tp_distance,
            stop_multiplier,
            target_multiplier,
        )

        opn_v = df["O"].to_numpy(dtype=np.float64, copy=False)
        cls_v = df["C"].to_numpy(dtype=np.float64, copy=False)
        hgh_v = df["H"].to_numpy(dtype=np.float64, copy=False)
        low_v = df["L"].to_numpy(dtype=np.float64, copy=False)
        entry_delay = resolve_entry_delay(ctx.exit_params)
        spreads = entry_spreads(ctx, df, entry_delay)
        max_bars = ctx.max_trade_bars if ctx.max_trade_bars else len(df)
        timeout_val = timeout_bars if timeout_bars else 0

        result = compute_targets_numba(
            opn_v,
            cls_v,
            hgh_v,
            low_v,
            tp_dist_arr,
            sl_dist_arr,
            spreads,
            spreads * 0.5,
            max_bars,
            timeout_val,
            nan_incomplete=True,
            entry_delay=entry_delay,
        )
        if return_durations:
            return result  # (tgt_l, tgt_s, dur_l, dur_s)
        return result[0], result[1]

    def resolve_distances(
        self,
        df: pd.DataFrame,
        tp: float,
        sl: float,
        ctx: "SimulationContext",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Resolve per-bar TP/SL distances from indicator columns.

        tp is used as r_multiple, sl is ignored (SL comes from the indicator).
        """
        r_multiple = tp if tp else (ctx.exit_params or {}).get("r_multiple", 2.0)

        ep = ctx.exit_params or {}
        sl_col_long = ep.get("sl_dist_column_long", "tpm_sl_dist_long")
        sl_col_short = ep.get("sl_dist_column_short", "tpm_sl_dist_short")
        min_sl_distance = ctx.spread * int(ep.get("min_sl_pips", 5))
        min_tp_distance = ctx.spread * int(ep.get("min_tp_pips", 10))
        stop_multiplier = float(ep.get("stop_multiplier", 1.0))
        target_multiplier = ep.get("target_multiplier")
        if target_multiplier is not None:
            target_multiplier = float(target_multiplier)

        return self._build_sl_tp_arrays(
            df,
            sl_col_long,
            sl_col_short,
            min_sl_distance,
            r_multiple,
            min_tp_distance,
            stop_multiplier,
            target_multiplier,
        )

    def get_cache_key(self, params: dict) -> str:
        r = params.get("r_multiple", 2.0)
        stop = params.get("stop_multiplier", 1.0)
        target = params.get("target_multiplier")
        timeout = params.get("timeout_bars")
        timeout_str = str(timeout) if timeout else "none"
        if stop == 1.0 and target is None:
            return f"structural_rr_r{r}_to{timeout_str}"
        return f"structural_rr_r{r}_sl{stop}_tp{target}_to{timeout_str}"

    @classmethod
    def get_default_params(cls) -> dict:
        return {
            "r_multiple": 2.0,
            "stop_multiplier": 1.0,
            "target_multiplier": None,
            "sl_dist_column_long": "tpm_sl_dist_long",
            "sl_dist_column_short": "tpm_sl_dist_short",
            "min_tp_pips": 10,
            "min_sl_pips": 5,
            "timeout_bars": None,
        }

    @classmethod
    def get_param_schema(cls) -> dict:
        return {
            "r_multiple": {
                "type": "float",
                "default": 2.0,
                "description": (
                    "Risk-reward ratio. TP = structural SL distance × r_multiple. "
                    "Maps to 'tp' in the grid config for optimization."
                ),
                "min": 0.5,
                "max": 5.0,
                "step": 0.5,
            },
            "stop_multiplier": {
                "type": "float",
                "default": 1.0,
                "description": "Scale the structural stop distance without changing an explicitly configured target distance.",
                "min": 0.1,
                "max": 5.0,
                "step": 0.1,
            },
            "target_multiplier": {
                "type": "float",
                "default": None,
                "description": "Optional target distance as a multiple of the original structural stop. When unset, target remains the scaled stop multiplied by r_multiple.",
                "min": 0.1,
                "max": 10.0,
                "step": 0.1,
            },
            "sl_dist_column_long": {
                "type": "string",
                "default": "tpm_sl_dist_long",
                "description": "Column containing the structural SL distance for long trades.",
            },
            "sl_dist_column_short": {
                "type": "string",
                "default": "tpm_sl_dist_short",
                "description": "Column containing the structural SL distance for short trades.",
            },
            "min_tp_pips": {
                "type": "int",
                "default": 10,
                "description": "Minimum TP distance in pips (spread multiples). Floor for very tight structures.",
                "min": 1,
                "max": 100,
                "step": 1,
            },
            "min_sl_pips": {
                "type": "int",
                "default": 5,
                "description": "Minimum SL distance in pips (spread multiples). Floor for very tight structures.",
                "min": 1,
                "max": 100,
                "step": 1,
            },
            "timeout_bars": {
                "type": "int",
                "default": None,
                "description": "Close trade after N bars if TP/SL not hit. None = no timeout.",
                "min": 1,
                "max": 500,
                "step": 1,
                "required": False,
            },
        }


__all__ = ["StructuralRRExitStrategy"]
