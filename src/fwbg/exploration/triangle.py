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
Triangles = tuple[NDArray[np.int64], FloatArray]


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
    # A tight stop is still at least this share of the mean true range away.
    min_risk: float = 0.5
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


def _triangles(prices: pd.DataFrame, study: TriangleStudy) -> Triangles:
    open_, high, low, close = (prices[c].to_numpy(dtype=np.float64) for c in "OHLC")
    found: Triangles = _find_triangles(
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
    return found


def _opposite_break(
    close: FloatArray, bar: int, side: int, levels: tuple[float, float], bars: int
) -> int | None:
    """First close beyond the far level after a close back inside the near one."""
    near, far = levels
    inside = False
    for t in range(bar + 1, min(len(close), bar + bars + 1)):
        inside = inside or side * (close[t] - near) < 0
        if inside and side * (close[t] - far) < 0:
            return t
    return None


def triangle_breaks(
    prices: pd.DataFrame, study: TriangleStudy, found: Triangles | None = None
) -> pd.DataFrame:
    """One row per break, known at its close.

    ``failed`` marks the break of the other side after a break that closed back
    inside; both sides then count at the level they had at the first break, for
    as many bars as the triangle was long.
    """
    high, low, close = (prices[c].to_numpy(dtype=np.float64) for c in "HLC")
    length, shape = found or _triangles(prices, study)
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
        j, way = confirmed[t], int(side[t])
        bars = int(length[j])
        start = j - bars + 1
        height, upper, down, lower, up = shape[j]
        ceiling, floor = upper + down * (t - j), lower + up * (t - j)
        margin = study.break_share * height
        shared = {
            "start": int(start),
            "confirmed": int(j),
            "target_distance": height,
            "slope": max(abs(down), abs(up)),
        }
        levels = (ceiling, floor - margin) if way > 0 else (floor, ceiling + margin)
        events = [(int(t), way, False)]
        opposite = _opposite_break(close, t, way, levels, bars)
        if opposite is not None:
            events.append((opposite, -way, True))
        for bar, direction, failed in events:
            # The stop lies beyond the last swing against the break.
            recent = slice(bar - max(3, bars // 3), bar + 1)
            extreme = low if direction > 0 else high
            rows.append(
                {
                    "bar": bar,
                    "side": direction,
                    "failed": failed,
                    "stop": low[recent].min() if direction > 0 else high[recent].max(),
                    "tight_stop": extreme[bar],
                    **shared,
                }
            )
    columns = "bar side failed start confirmed stop tight_stop target_distance slope"
    frame = pd.DataFrame(rows, columns=columns.split())
    # Several first breaks can fail at the same bar; the latest triangle counts.
    return (
        frame.sort_values(["bar", "failed", "confirmed"], kind="stable")
        .drop_duplicates(["bar", "failed"], keep="last")
        .reset_index(drop=True)
    )


def triangle_trades(
    prices: pd.DataFrame,
    study: TriangleStudy,
    horizon: int,
    *,
    found: Triangles | None = None,
    failed: bool = False,
    tight: bool = False,
) -> pd.DataFrame:
    """What comes first after each break, for the break and for its reverse.

    The reverse enters at the same open with the same distances. A break during
    an earlier trade is skipped.
    """
    arrays = [prices[c].to_numpy(dtype=np.float64) for c in "OCHL"]
    open_ = arrays[0]
    phases = phase_frame(prices, QuietStudy(study.split), horizon)
    period, scale = phases["period"], phases["scale"].to_numpy()
    events = triangle_breaks(prices, study, found)
    rows, free = [], 0
    for event in events[events["failed"] == failed].itertuples():
        i, side = event.bar, event.side
        if i < free or not period.iloc[i] or not scale[i] > 0:
            continue
        risk = side * (open_[i + 1] - (event.tight_stop if tight else event.stop))
        if tight:
            risk = max(risk, study.min_risk * scale[i])
        if risk <= 0:
            continue
        row = {
            "period": period.iloc[i],
            "side": side,
            # 45 degrees: one mean true range per bar.
            "degrees": np.degrees(np.arctan(event.slope / scale[i])),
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
    columns = "period side degrees even_rate break_target break_stop reverse_target reverse_stop"
    return pd.DataFrame(
        [row for _, row in rows],
        index=pd.DatetimeIndex([time for time, _ in rows]),
        columns=columns.split(),
    )


def side_stability(
    prices: pd.DataFrame, study: TriangleStudy, found: Triangles | None = None
) -> pd.DataFrame:
    """For each side of a confirmed triangle: its angle, and whether the next
    touch held, meaning no close beyond the break margin until ``touch_bars`` later.

    Triangles are taken one after the other, never two during the life of one.
    """
    high, low, close = (prices[c].to_numpy(dtype=np.float64) for c in "HLC")
    scale = phase_frame(prices, QuietStudy(study.split), 1)["scale"].to_numpy()
    length, shape = found or _triangles(prices, study)
    rows, free = [], 0
    for j in np.flatnonzero(length):
        life = int(length[j] * study.life_share)
        if j < free or not scale[j] > 0 or j + life + study.touch_bars >= len(close):
            continue
        free = j + life + study.touch_bars + 1
        height, upper, down, lower, up = shape[j]
        for sign, level, slope, wick in ((1, upper, down, high), (-1, lower, up, low)):
            for t in range(j + 1, j + life + 1):
                if sign * (wick[t] - (level + slope * (t - j))) < (
                    -study.touch_share * height
                ):
                    continue
                after = np.arange(t, t + study.touch_bars + 1)
                beyond = sign * (close[after] - (level + slope * (after - j)))
                rows.append(
                    {
                        "degrees": np.degrees(np.arctan(abs(slope) / scale[j])),
                        "holds": bool((beyond <= study.break_share * height).all()),
                    }
                )
                break
    return pd.DataFrame(rows, columns=["degrees", "holds"])


STEEP, TIGHT, FAILED = (
    "edge of the break: flat vs steep sides",
    "target first, tight stop: break vs reverse trade",
    "target first after a failed break: opposite break vs reverse trade",
)
ANGLES = (0, 2, 4, 6, 8, 10, 15, 90)


def _pairs(trades: pd.DataFrame) -> pd.DataFrame:
    """Each trade next to its reverse."""
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "first": name == "break",
                    "value": trades[f"{name}_target"].astype(float),
                    "stop": trades[f"{name}_stop"].astype(float),
                    "even_rate": trades["even_rate"].astype(float),
                }
            )
            for name in ("break", "reverse")
        ]
    )


def _by_angle(trades: pd.DataFrame, median: float) -> pd.DataFrame:
    """The edge, target of the break minus target of its reverse, of flat and
    steep triangles; it is free of the distances, which differ between them."""
    edge = trades["break_target"].astype(float) - trades["reverse_target"].astype(float)
    return pd.DataFrame(
        {
            "first": trades["degrees"] <= median,
            "value": edge,
            "stop": trades["break_stop"].astype(float),
            "even_rate": trades["even_rate"].astype(float),
        }
    )


def _angle_table(rows: pd.DataFrame, value: str) -> list[dict]:
    bins = pd.cut(rows["degrees"], ANGLES, include_lowest=True)
    return [
        {
            "degrees": f"{int(max(0, k.left))}-{int(k.right)}",
            "count": len(part),
            value: float(part[value].mean()) if len(part) else None,
        }
        for k, part in rows.groupby(bins, observed=False)
    ]


def analyze_triangles(
    markets: Mapping[str, pd.DataFrame], study: TriangleStudy, horizon: int
) -> dict:
    """Rates of both groups and the pooled effect of each test, by period."""
    tables: dict[tuple[str, str], list[pd.DataFrame]] = {}
    sides, plain = [], []
    for prices in markets.values():
        found = _triangles(prices, study)
        first = triangle_trades(prices, study, horizon, found=found)
        tight = triangle_trades(prices, study, horizon, found=found, tight=True)
        failed = triangle_trades(
            prices, study, horizon, found=found, failed=True, tight=True
        )
        median = first["degrees"][first["period"] == PERIODS[0]].median()
        sides.append(side_stability(prices, study, found))
        plain.append(first)
        for period in PERIODS:

            def now(trades: pd.DataFrame, period: str = period) -> pd.DataFrame:
                return trades[trades["period"] == period]

            for name, table in (
                (STEEP, _by_angle(now(first), median)),
                (TIGHT, _pairs(now(tight))),
                (FAILED, _pairs(now(failed))),
            ):
                tables.setdefault((name, period), []).append(table)
    tests: dict[str, dict] = {}
    groups: dict[str, dict] = {}
    for (name, period), parts in tables.items():
        rows = pd.concat(parts)
        groups.setdefault(name, {})[period] = {
            key: {
                "count": len(part),
                "rate": float(part["value"].mean()) if len(part) else None,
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
            parts, "first", "value", 1.0, study.tests
        )
    for result in tests.values():
        result["passes"] = passes(result)
    trades = pd.concat(plain)
    trades["edge"] = trades["break_target"].astype(float) - trades[
        "reverse_target"
    ].astype(float)
    return {
        "analysis": "triangle",
        "notice": "Descriptive: first touch of target or stop without costs; no P&L.",
        "study": asdict(study),
        "max_bars_forward": horizon,
        "symbols": sorted(markets),
        "groups": groups,
        "tests": tests,
        "stability_by_angle": _angle_table(pd.concat(sides), "holds"),
        "edge_by_angle": _angle_table(trades, "edge"),
    }
