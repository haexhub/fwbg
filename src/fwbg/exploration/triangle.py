"""Converging triangles: lower highs, higher lows, then a close through a side.

The upper side runs from the highest high along the later highs, the lower side
from the lowest low along the later lows, both fixed at the bar before the
break. Descriptive only, like the quiet phases, whose sampling and pooled
effect are reused.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numba import njit
from numpy.typing import NDArray

from fwbg.exploration.quiet import (
    LARGE_QUANTILE,
    PERIODS,
    QuietStudy,
    compare_groups,
    passes,
    phase_frame,
    spaced,
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TriangleStudy:
    split: str
    min_bars: int = 20
    max_bars: int = 120
    # Both turning points lie in this first part of the triangle.
    pivot_share: float = 0.2
    # The sides have closed in to at most this share of the first height.
    max_gap: float = 0.5
    # Highs and lows this close to the turning point do not set the side's slope.
    skip_bars: int = 3
    # Each side is touched a second time after at least this share of the length.
    touch_share: float = 0.5
    tests: int = 1

    def __post_init__(self) -> None:
        pd.Timestamp(self.split)
        if self.tests < 1:
            raise ValueError("the number of tests must be positive")


@njit(cache=False)
def _side(values: FloatArray, pivot: int, last: int, skip: int) -> tuple[float, int]:
    """Slope of the lowest line from the pivot that no later value exceeds, and
    the bar where it touches."""
    slope, touch = -np.inf, pivot
    for k in range(pivot + skip, last + 1):
        candidate = (values[k] - values[pivot]) / (k - pivot)
        if candidate > slope:
            slope, touch = candidate, k
    return slope, touch


@njit(cache=False)
def find_triangles(
    high: FloatArray,
    low: FloatArray,
    close: FloatArray,
    min_bars: int,
    max_bars: int,
    pivot_share: float,
    max_gap: float,
    skip: int,
    touch_share: float,
) -> tuple[NDArray[np.int64], FloatArray, FloatArray]:
    """Per bar the length of the longest triangle ending there (0: none), and
    both sides extended to the next bar."""
    n = len(close)
    length = np.zeros(n, dtype=np.int64)
    upper, lower = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(min_bars - 1, n):
        # Walk back once and remember where the extremes of [start, i] are.
        top, bottom = i, i
        for start in range(i - 1, max(-1, i - max_bars), -1):
            new_top, new_bottom = high[start] >= high[top], low[start] <= low[bottom]
            if new_top:
                top = start
            if new_bottom:
                bottom = start
            bars = i - start + 1
            # A triangle begins at a turning point.
            if not (new_top or new_bottom) or new_top and new_bottom:
                continue
            if bars < min_bars or max(top, bottom) - start > pivot_share * bars:
                continue
            if i - max(top, bottom) < 2 * skip:
                continue
            down, high_touch = _side(high, top, i, skip)
            up, low_touch = _side(-low, bottom, i, skip)
            up = -up
            if down >= 0 or up <= 0:
                continue
            if min(high_touch - top, low_touch - bottom) < touch_share * bars:
                continue
            first = high[top] - low[bottom]
            ceiling = high[top] + down * (i + 1 - top)
            floor = low[bottom] + up * (i + 1 - bottom)
            if not 0 < ceiling - floor <= max_gap * first:
                continue
            inside = True
            for k in range(max(top, bottom) + 1, i + 1):
                if close[k] > high[top] + down * (k - top) or close[k] < low[
                    bottom
                ] + up * (k - bottom):
                    inside = False
                    break
            if inside:
                length[i], upper[i], lower[i] = bars, ceiling, floor
    return length, upper, lower


def triangle_frame(
    prices: pd.DataFrame, study: TriangleStudy, horizon: int
) -> pd.DataFrame:
    """Triangle state and breaks known at each close, plus the outcome after it."""
    base = phase_frame(prices, QuietStudy(study.split), horizon)
    out = base[["scale", "move", "excursion", "end", "period"]].copy()
    high, low, close = (prices[c].to_numpy(dtype=np.float64) for c in "HLC")
    length, upper, lower = find_triangles(
        high,
        low,
        close,
        study.min_bars,
        study.max_bars,
        study.pivot_share,
        study.max_gap,
        study.skip_bars,
        study.touch_share,
    )
    out["length"] = length
    out["upper"], out["lower"] = upper, lower
    before = out[["length", "upper", "lower"]].shift(1)
    out["triangle_break"] = (close > before["upper"]).astype(int) - (
        close < before["lower"]
    ).astype(int)
    out["broken_length"] = before["length"].where(out["triangle_break"] != 0, 0)
    # The trend that led into the triangle, as long as the triangle itself.
    starts = np.arange(len(out)) - before["length"].fillna(0).to_numpy(dtype=np.int64)
    origins = starts - before["length"].fillna(0).to_numpy(dtype=np.int64)
    trend = np.zeros(len(out))
    known = (before["length"].to_numpy() > 0) & (origins >= 0)
    trend[known] = np.sign(close[starts[known]] - close[origins[known]])
    out["trend"] = trend
    # Any other break of the last 24 bars' range is the comparison.
    near_triangle = before["length"].fillna(0) > 0
    out["other_break"] = base["breakout"].where(~near_triangle, 0)
    return out


LARGE, FOLLOW, CARRY, TREND = (
    "large move: triangle break vs other break",
    "up after triangle break up vs down",
    "carries: triangle break vs other break",
    "carries: triangle break with trend vs against",
)
LABELS = {LARGE: "large", FOLLOW: "up", CARRY: "carries", TREND: "carries"}


def _groups(data: pd.DataFrame) -> dict[str, tuple[pd.Series, pd.Series]]:
    side, other = data["triangle_break"], data["other_break"]
    return {
        LARGE: (side != 0, other != 0),
        FOLLOW: (side > 0, side < 0),
        CARRY: (side != 0, other != 0),
        TREND: (side * data["trend"] > 0, side * data["trend"] < 0),
    }


def analyze_triangles(
    markets: Mapping[str, pd.DataFrame], study: TriangleStudy, horizon: int
) -> dict:
    """Rates of both groups and the pooled effect of each test, by period."""
    tables: dict[tuple[str, str], list[pd.DataFrame]] = {}
    for prices in markets.values():
        data = triangle_frame(prices, study, horizon)
        known = data["scale"].notna() & data["move"].notna()
        discovery = data["excursion"][known & (data["period"] == PERIODS[0])]
        side = data["triangle_break"].where(
            data["triangle_break"] != 0, data["other_break"]
        )
        data["large"] = data["excursion"] >= discovery.quantile(LARGE_QUANTILE)
        data["up"] = data["move"] > 0
        data["gain"] = data["move"] * side
        data["carries"] = data["gain"] > 0
        for name, (first, second) in _groups(data).items():
            for period in PERIODS:
                eligible = known & (data["period"] == period)
                rows = [
                    spaced((eligible & group).to_numpy(), horizon)
                    for group in (first, second)
                ]
                part = data.iloc[np.sort(np.concatenate(rows))]
                tables.setdefault((name, period), []).append(
                    part.assign(first=first.loc[part.index])
                )
    tests: dict[str, dict] = {}
    groups: dict[str, dict] = {}
    for (name, period), parts in tables.items():
        rows = pd.concat(parts)
        groups.setdefault(name, {})[period] = {
            key: {
                "count": len(part),
                "rate": float(part[LABELS[name]].mean()) if len(part) else None,
                "mean_gain": float(part["gain"].mean()) if len(part) else None,
            }
            for key, part in (
                ("first", rows[rows["first"]]),
                ("second", rows[~rows["first"]]),
            )
        }
        tests.setdefault(name, {})[period] = compare_groups(
            parts, "first", LABELS[name], 1.0, study.tests
        )
    for result in tests.values():
        result["passes"] = passes(result)
    return {
        "analysis": "triangle",
        "notice": "Descriptive: no fills, costs or P&L. Moves in units of the prior mean true range.",
        "study": asdict(study),
        "max_bars_forward": horizon,
        "symbols": sorted(markets),
        "groups": groups,
        "tests": tests,
    }
