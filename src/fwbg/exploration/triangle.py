"""Converging triangles: two confirmed sides, closes inside, then a break.

Each side is the tangent along the candle bodies that rests on one body in the
first and one in the second half of the triangle. Once both sides are confirmed
they stay fixed, and only a later close through one of them is a break. What
comes first after a break, target or stop, is decided by the standard trade
kernel without costs. Descriptive only, like the quiet phases, whose pooled
effect is reused.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numba import njit
from numpy.typing import NDArray

from fwbg.exploration.quiet import (
    PERIODS,
    QuietStudy,
    compare_groups,
    passes,
    phase_frame,
)
from fwbg.simulation.numba_core import _simulate_trade_numba

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TriangleStudy:
    split: str
    min_bars: int = 15
    max_bars: int = 80
    # Shares of the first height: gap left at the end, and slope of a flat side
    # against the triangle over its whole length.
    max_gap: float = 0.4
    flat: float = 0.05
    # Both sides are first touched in this first part of the triangle.
    early_share: float = 0.25
    # Bodies return over at least this share of the first swing, so that a strong
    # move before the triangle does not count as its first side.
    min_return: float = 2 / 3
    # Separate touches of each side: this close to it, this many bars apart and
    # with a body beyond the middle in between.
    touches: int = 2
    touch_share: float = 0.1
    touch_bars: int = 3
    # Closes inside the fixed sides before a break counts.
    inside_bars: int = 2
    # A break closes at least this share of the first height beyond the side.
    break_share: float = 0.05
    # Fixed sides expire after this share of the triangle's length.
    life_share: float = 1 / 3
    tests: int = 1

    def __post_init__(self) -> None:
        pd.Timestamp(self.split)
        if self.tests < 1:
            raise ValueError("the number of tests must be positive")


@njit(cache=False)
def _tangent(values: FloatArray, start: int, end: int) -> tuple[int, int]:
    """The two bars, one per half, whose line no value in [start, end] exceeds."""
    middle = (start + end) // 2
    left, right = start, middle + 1
    for k in range(start, middle + 1):
        if values[k] > values[left]:
            left = k
    while True:
        new_right = middle + 1
        for k in range(middle + 1, end + 1):
            if (values[k] - values[left]) * (new_right - left) > (
                values[new_right] - values[left]
            ) * (k - left):
                new_right = k
        new_left = start
        for k in range(start, middle + 1):
            if (values[new_right] - values[k]) * (new_right - new_left) < (
                values[new_right] - values[new_left]
            ) * (new_right - k):
                new_left = k
        if new_left == left and new_right == right:
            return left, right
        left, right = new_left, new_right


@njit(cache=False)
def _touches(
    distance: FloatArray, beyond_middle: NDArray[np.bool_], limit: float, apart: int
) -> int:
    count, last, free = 0, -apart, True
    for k in range(len(distance)):
        if distance[k] <= limit:
            if free and k - last >= apart:
                count += 1
                free = False
            last = k
        if beyond_middle[k]:
            free = True
    return count


@njit(cache=False)
def _find_triangles(
    top: FloatArray,
    bottom: FloatArray,
    high: FloatArray,
    low: FloatArray,
    min_bars: int,
    max_bars: int,
    max_gap: float,
    flat: float,
    early_share: float,
    min_return: float,
    touches: int,
    touch_share: float,
    touch_bars: int,
) -> tuple[NDArray[np.int64], FloatArray]:
    """Per bar the longest triangle ending there: its length (0: none) and
    height, then value at that bar and slope of the upper and the lower side."""
    n = len(top)
    length = np.zeros(n, dtype=np.int64)
    shape = np.full((n, 5), np.nan)
    mirrored = -bottom
    for i in range(min_bars - 1, n):
        for bars in range(min(max_bars, i + 1), min_bars - 1, -1):
            start = i - bars + 1
            a, b = _tangent(top, start, i)
            c, d = _tangent(mirrored, start, i)
            # A triangle begins where one side is touched, soon also the other.
            if min(a, c) != start or max(a, c) - start > early_share * bars:
                continue
            swing = top[a] - bottom[c]
            if a < c:
                back = top[c : i + 1].max() - bottom[c]
            else:
                back = top[a] - bottom[a : i + 1].min()
            if back < min_return * swing:
                continue
            down = (top[b] - top[a]) / (b - a)
            up = (bottom[d] - bottom[c]) / (d - c)
            upper = top[a] + down * (np.arange(start, i + 2) - a)
            lower = bottom[c] + up * (np.arange(start, i + 2) - c)
            height = upper[0] - lower[0]
            if height <= 0 or not 0 < upper[-1] - lower[-1] <= max_gap * height:
                continue
            if down * bars > flat * height or up * bars < -flat * height:
                continue
            upper, lower = upper[:-1], lower[:-1]
            middle, span = (upper + lower) / 2, slice(start, i + 1)
            limit = touch_share * height
            if (
                _touches(upper - high[span], bottom[span] < middle, limit, touch_bars)
                < touches
                or _touches(low[span] - lower, top[span] > middle, limit, touch_bars)
                < touches
            ):
                continue
            length[i] = bars
            shape[i] = np.array([height, upper[-1], down, lower[-1], up])
            break
    return length, shape


@njit(cache=False)
def _find_breaks(
    close: FloatArray,
    length: NDArray[np.int64],
    shape: FloatArray,
    inside_bars: int,
    break_share: float,
    life_share: float,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Per bar the side broken there and the bar that confirmed the triangle."""
    n = len(close)
    side = np.zeros(n, dtype=np.int64)
    confirmed = np.full(n, -1, dtype=np.int64)
    for j in np.flatnonzero(length):
        height, upper, down, lower, up = shape[j]
        margin = break_share * height
        for t in range(j + 1, min(n, j + inside_bars + int(length[j] * life_share))):
            ceiling, floor = upper + down * (t - j), lower + up * (t - j)
            if ceiling <= floor:
                break
            if t - j <= inside_bars:
                if not floor <= close[t] <= ceiling:
                    break
            elif close[t] > ceiling + margin or close[t] < floor - margin:
                # The latest confirmed triangle describes the break.
                side[t] = 1 if close[t] > ceiling else -1
                confirmed[t] = j
                break
    return side, confirmed


def triangle_breaks(prices: pd.DataFrame, study: TriangleStudy) -> pd.DataFrame:
    """One row per break, known at its close: side, stop level and target distance."""
    open_, high, low, close = (prices[c].to_numpy(dtype=np.float64) for c in "OHLC")
    length, shape = _find_triangles(
        np.maximum(open_, close),
        np.minimum(open_, close),
        high,
        low,
        study.min_bars,
        study.max_bars,
        study.max_gap,
        study.flat,
        study.early_share,
        study.min_return,
        study.touches,
        study.touch_share,
        study.touch_bars,
    )
    side, confirmed = _find_breaks(
        close,
        length,
        shape,
        study.inside_bars,
        study.break_share,
        study.life_share,
    )
    rows = []
    for t in np.flatnonzero(side):
        j = confirmed[t]
        bars = int(length[j])
        start = j - bars + 1
        # The stop lies beyond the last swing against the break.
        recent = slice(t - max(3, bars // 3), t + 1)
        rows.append(
            {
                "bar": int(t),
                "side": int(side[t]),
                "start": int(start),
                "confirmed": int(j),
                "stop": low[recent].min() if side[t] > 0 else high[recent].max(),
                "target_distance": shape[j, 0],
                "trend": np.sign(close[start] - close[start - bars])
                if start >= bars
                else 0.0,
            }
        )
    columns = "bar side start confirmed stop target_distance trend".split()
    return pd.DataFrame(rows, columns=columns)


def triangle_trades(
    prices: pd.DataFrame, study: TriangleStudy, horizon: int
) -> pd.DataFrame:
    """What comes first after each break, for the break and for its reverse.

    The reverse enters at the same open with the same distances. A break during
    an earlier trade is skipped.
    """
    arrays = [prices[c].to_numpy(dtype=np.float64) for c in "OCHL"]
    open_ = arrays[0]
    period = phase_frame(prices, QuietStudy(study.split), horizon)["period"]
    rows, free = [], 0
    for event in triangle_breaks(prices, study).itertuples():
        i, side = event.bar, event.side
        if i < free or not period.iloc[i]:
            continue
        risk = side * (open_[i + 1] - event.stop)
        if risk <= 0:
            continue
        row = {
            "period": period.iloc[i],
            "side": side,
            "trend": event.trend,
            "even_rate": risk / (risk + event.target_distance),
        }
        for name, direction in (("break", side), ("reverse", -side)):
            _, exit_bar, _, reason = _simulate_trade_numba(
                *arrays, i, direction, event.target_distance, risk, 0.0, 0.0, horizon, 0
            )
            row[f"{name}_target"] = reason == 0
            row[f"{name}_stop"] = reason == 1
            if name == "break":
                free = exit_bar if reason >= 0 else i + horizon
        rows.append((prices.index[i], row))
    columns = "period side trend even_rate break_target break_stop reverse_target reverse_stop"
    return pd.DataFrame(
        [row for _, row in rows],
        index=pd.DatetimeIndex([time for time, _ in rows]),
        columns=columns.split(),
    )


DIRECTION, TREND = (
    "target first: with the break vs reverse trade",
    "target first: break with trend vs against",
)


def _compared(trades: pd.DataFrame) -> dict[str, pd.DataFrame]:
    def group(rows: pd.DataFrame, trade: str, first: bool) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "first": first,
                "target": rows[f"{trade}_target"].astype(bool),
                "stop": rows[f"{trade}_stop"].astype(bool),
                "even_rate": rows["even_rate"].astype(float),
            }
        )

    along = trades["side"] * trades["trend"]
    return {
        DIRECTION: pd.concat(
            [group(trades, "break", True), group(trades, "reverse", False)]
        ),
        TREND: pd.concat(
            [
                group(trades[along > 0], "break", True),
                group(trades[along < 0], "break", False),
            ]
        ),
    }


def analyze_triangles(
    markets: Mapping[str, pd.DataFrame], study: TriangleStudy, horizon: int
) -> dict:
    """Rates of both groups and the pooled effect of each test, by period."""
    tables: dict[tuple[str, str], list[pd.DataFrame]] = {}
    for prices in markets.values():
        trades = triangle_trades(prices, study, horizon)
        for period in PERIODS:
            for name, table in _compared(trades[trades["period"] == period]).items():
                tables.setdefault((name, period), []).append(table)
    tests: dict[str, dict] = {}
    groups: dict[str, dict] = {}
    for (name, period), parts in tables.items():
        rows = pd.concat(parts)
        groups.setdefault(name, {})[period] = {
            key: {
                "count": len(part),
                "rate": float(part["target"].mean()) if len(part) else None,
                "stop_rate": float(part["stop"].mean()) if len(part) else None,
                # Target rate of a price without direction, given both distances.
                "even_rate": float(part["even_rate"].mean()) if len(part) else None,
            }
            for key, part in (
                ("first", rows[rows["first"]]),
                ("second", rows[~rows["first"]]),
            )
        }
        tests.setdefault(name, {})[period] = compare_groups(
            parts, "first", "target", 1.0, study.tests
        )
    for result in tests.values():
        result["passes"] = passes(result)
    return {
        "analysis": "triangle",
        "notice": "Descriptive: first touch of target or stop without costs; no P&L.",
        "study": asdict(study),
        "max_bars_forward": horizon,
        "symbols": sorted(markets),
        "groups": groups,
        "tests": tests,
    }
