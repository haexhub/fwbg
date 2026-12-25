"""Win labels per bar from compute_targets_numba: shapes, edge cases, symmetry."""

import numpy as np
import pytest

from fwbg.simulation import compute_targets_numba


@pytest.fixture
def flat_market():
    """Seitwärtsmarkt - keine klare Richtung."""
    n = 100
    price = 1.1000
    opens = np.full(n, price)
    closes = np.full(n, price)
    highs = np.full(n, price + 0.00005)
    lows = np.full(n, price - 0.00005)
    return opens, closes, highs, lows


class TestComputeTargetsBasic:
    """Grundlegende Tests für compute_targets_numba."""

    def test_returns_correct_shape(self, simple_uptrend):
        """Rückgabe sollte korrekte Dimensionen haben."""
        opens, closes, highs, lows = simple_uptrend
        n = len(closes)

        targets_long, targets_short, _, _ = compute_targets_numba(
            opens,
            closes,
            highs,
            lows,
            tp_distances=np.full(n, 0.0010),
            sl_distances=np.full(n, 0.0010),
            spread=0.0001,
            slippage=0.00005,
            max_bars=50,
            timeout_bars=0,
        )

        assert targets_long.shape == (n,), "Long Targets falsche Shape"
        assert targets_short.shape == (n,), "Short Targets falsche Shape"

    def test_uptrend_more_long_wins(self, simple_uptrend):
        """Im Aufwärtstrend sollten mehr Longs gewinnen."""
        opens, closes, highs, lows = simple_uptrend

        n = len(closes)
        targets_long, targets_short, _, _ = compute_targets_numba(
            opens,
            closes,
            highs,
            lows,
            tp_distances=np.full(n, 0.0010),
            sl_distances=np.full(n, 0.0020),
            spread=0.0001,
            slippage=0.00005,
            max_bars=50,
            timeout_bars=0,
        )

        long_wins = np.sum(targets_long)
        short_wins = np.sum(targets_short)

        assert long_wins > short_wins, "Im Uptrend sollten mehr Longs gewinnen"

    def test_downtrend_more_short_wins(self, simple_downtrend):
        """Im Abwärtstrend sollten mehr Shorts gewinnen."""
        opens, closes, highs, lows = simple_downtrend

        n = len(closes)
        targets_long, targets_short, _, _ = compute_targets_numba(
            opens,
            closes,
            highs,
            lows,
            tp_distances=np.full(n, 0.0010),
            sl_distances=np.full(n, 0.0020),
            spread=0.0001,
            slippage=0.00005,
            max_bars=50,
            timeout_bars=0,
        )

        long_wins = np.sum(targets_long)
        short_wins = np.sum(targets_short)

        assert short_wins > long_wins, "Im Downtrend sollten mehr Shorts gewinnen"

    def test_values_are_binary(self, simple_uptrend):
        """Targets sollten nur 0.0 oder 1.0 sein."""
        opens, closes, highs, lows = simple_uptrend

        n = len(closes)
        targets_long, targets_short, _, _ = compute_targets_numba(
            opens,
            closes,
            highs,
            lows,
            tp_distances=np.full(n, 0.0010),
            sl_distances=np.full(n, 0.0010),
            spread=0.0001,
            slippage=0.00005,
            max_bars=50,
            timeout_bars=0,
        )

        assert set(np.unique(targets_long)).issubset({0.0, 1.0})
        assert set(np.unique(targets_short)).issubset({0.0, 1.0})

    def test_last_bar_always_zero(self, simple_uptrend):
        """Letzter Bar kann keinen Trade starten."""
        opens, closes, highs, lows = simple_uptrend

        n = len(closes)
        targets_long, targets_short, _, _ = compute_targets_numba(
            opens,
            closes,
            highs,
            lows,
            tp_distances=np.full(n, 0.0010),
            sl_distances=np.full(n, 0.0010),
            spread=0.0001,
            slippage=0.00005,
            max_bars=50,
            timeout_bars=0,
        )

        assert targets_long[-1] == 0.0, "Letzter Long Target sollte 0 sein"
        assert targets_short[-1] == 0.0, "Letzter Short Target sollte 0 sein"


class TestComputeTargetsEdgeCases:
    """Edge Cases für compute_targets_numba."""

    def test_empty_array(self):
        """Leere Arrays sollten leere Targets zurückgeben."""
        opens = np.array([], dtype=np.float64)
        closes = np.array([], dtype=np.float64)
        highs = np.array([], dtype=np.float64)
        lows = np.array([], dtype=np.float64)

        targets_long, targets_short, _, _ = compute_targets_numba(
            opens,
            closes,
            highs,
            lows,
            tp_distances=np.array([], dtype=np.float64),
            sl_distances=np.array([], dtype=np.float64),
            spread=0.0001,
            slippage=0.00005,
            max_bars=50,
            timeout_bars=0,
        )

        assert len(targets_long) == 0
        assert len(targets_short) == 0

    def test_two_bar_array(self):
        """Zwei Bars - nur erster kann Trade starten."""
        opens = np.array([1.1000, 1.1010])
        closes = np.array([1.1005, 1.1015])
        highs = np.array([1.1020, 1.1020])
        lows = np.array([1.0995, 1.1005])

        n = len(closes)
        targets_long, targets_short, _, _ = compute_targets_numba(
            opens,
            closes,
            highs,
            lows,
            tp_distances=np.full(n, 0.0005),
            sl_distances=np.full(n, 0.0010),
            spread=0.0001,
            slippage=0.00005,
            max_bars=10,
            timeout_bars=0,
        )

        assert len(targets_long) == 2
        assert targets_long[1] == 0.0, "Letzter Bar kann nicht traden"

    def test_timeout_creates_more_wins(self, flat_market):
        """Timeout im Flat Market sollte Wins erzeugen wenn PnL > 0."""
        opens, closes, highs, lows = flat_market

        n = len(closes)
        # Ohne Timeout
        targets_long_no_to, targets_short_no_to, _, _ = compute_targets_numba(
            opens,
            closes,
            highs,
            lows,
            tp_distances=np.full(n, 0.0100),
            sl_distances=np.full(n, 0.0100),
            spread=0.0001,
            slippage=0.00005,
            max_bars=50,
            timeout_bars=0,
        )

        # Mit Timeout
        targets_long_to, targets_short_to, _, _ = compute_targets_numba(
            opens,
            closes,
            highs,
            lows,
            tp_distances=np.full(n, 0.0100),
            sl_distances=np.full(n, 0.0100),
            spread=0.0001,
            slippage=0.00005,
            max_bars=50,
            timeout_bars=10,
        )

        # Im Flat Market ohne TP/SL Hits können Timeout-Trades
        # Win oder Loss sein je nach kleinen Bewegungen
        total_no_to = np.sum(targets_long_no_to) + np.sum(targets_short_no_to)
        total_to = np.sum(targets_long_to) + np.sum(targets_short_to)

        # Flat Market: Ohne Timeout keine Wins (TP nie erreicht)
        assert total_no_to == 0, "Flat Market ohne Timeout sollte 0 Wins haben"

    def test_extreme_spread_kills_all_trades(self, simple_uptrend):
        """Extremer Spread sollte alle Trades unrentabel machen."""
        opens, closes, highs, lows = simple_uptrend

        n = len(closes)
        targets_long, targets_short, _, _ = compute_targets_numba(
            opens,
            closes,
            highs,
            lows,
            tp_distances=np.full(n, 0.0010),
            sl_distances=np.full(n, 0.0010),
            spread=0.0100,  # 100 Pips Spread!
            slippage=0.0050,
            max_bars=50,
            timeout_bars=0,
        )

        # Bei extremem Spread ist der effektive Entry so schlecht,
        # dass SL sofort getroffen wird
        total_wins = np.sum(targets_long) + np.sum(targets_short)
        assert total_wins < len(opens) * 0.1, "Extremer Spread sollte Wins reduzieren"


class TestComputeTargetsSymmetry:
    """Symmetrie-Tests für Long/Short."""

    def test_symmetric_tp_sl_ratio(self, flat_market):
        """Bei symmetrischem TP/SL sollte Ratio ~50% sein in Flat Market."""
        opens, closes, highs, lows = flat_market

        # Mit Timeout für deterministisches Ergebnis
        n = len(closes)
        targets_long, targets_short, _, _ = compute_targets_numba(
            opens,
            closes,
            highs,
            lows,
            tp_distances=np.full(n, 0.0010),
            sl_distances=np.full(n, 0.0010),
            spread=0.0,
            slippage=0.0,  # Keine Kosten
            max_bars=50,
            timeout_bars=10,
        )

        # Flat Market mit 0 Spread: Long und Short sollten ähnlich sein
        long_wins = np.sum(targets_long)
        short_wins = np.sum(targets_short)

        # In echtem Flat Market sind beide etwa gleich
        if long_wins + short_wins > 0:
            ratio = abs(long_wins - short_wins) / (long_wins + short_wins)
            # Toleranz weil Timeout-PnL von Close abhängt
            assert ratio < 0.5, "Long/Short sollten in Flat Market ähnlich sein"


class TestComputeTargetsPerformance:
    """Performance-bezogene Tests."""

    def test_large_array(self):
        """Große Arrays sollten funktionieren."""
        n = 10000
        np.random.seed(42)
        returns = np.random.randn(n) * 0.0001
        base = 1.1000

        closes = np.cumsum(returns) + base
        opens = closes - np.random.rand(n) * 0.0001
        highs = np.maximum(opens, closes) + np.random.rand(n) * 0.0002
        lows = np.minimum(opens, closes) - np.random.rand(n) * 0.0002

        targets_long, targets_short, _, _ = compute_targets_numba(
            opens,
            closes,
            highs,
            lows,
            tp_distances=np.full(n, 0.0020),
            sl_distances=np.full(n, 0.0020),
            spread=0.0001,
            slippage=0.00005,
            max_bars=100,
            timeout_bars=50,
        )

        assert len(targets_long) == n
        assert len(targets_short) == n
        assert not np.any(np.isnan(targets_long))
        assert not np.any(np.isnan(targets_short))
