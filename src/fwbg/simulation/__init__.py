"""
Simulation Module - Trade-Simulation und Numba-Kernfunktionen.
"""

from .numba_core import (  # noqa: F401
    _simulate_trade_numba,
    _simulate_trade_trailing_numba,
    _simulate_trade_scale_in_numba,
)
from .target_kernel import compute_targets_numba, per_bar
from .trade import (
    DEFAULT_ENTRY_DELAY,
    resolve_entry_delay,
    simulate_pro_trade,
    analyze_sl_potential,
    analyze_tp_potential,
    compute_session_mask,
    calculate_sharpe_ratio,
    calculate_calmar_ratio,
    monte_carlo_permutation_test,
    monte_carlo_equity_simulation,
    adjust_risk_for_target_dd,
    find_optimal_circuit_breaker,
    calculate_equity_smoothness,
    pnl_to_returns,
)
from .equity import simulate_equity, simulate_equity_from_pnl, filter_correlated_assets

__all__ = [
    "_simulate_trade_numba",
    "_simulate_trade_trailing_numba",
    "_simulate_trade_scale_in_numba",
    "compute_targets_numba",
    "per_bar",
    "DEFAULT_ENTRY_DELAY",
    "resolve_entry_delay",
    "simulate_pro_trade",
    "analyze_sl_potential",
    "analyze_tp_potential",
    "compute_session_mask",
    "calculate_sharpe_ratio",
    "calculate_calmar_ratio",
    "monte_carlo_permutation_test",
    "monte_carlo_equity_simulation",
    "adjust_risk_for_target_dd",
    "find_optimal_circuit_breaker",
    "calculate_equity_smoothness",
    "pnl_to_returns",
    "simulate_equity",
    "simulate_equity_from_pnl",
    "filter_correlated_assets",
]
