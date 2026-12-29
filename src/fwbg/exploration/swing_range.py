"""Wide sideways ranges: do completed or failed breaks tell the next direction?

A range is a window whose closes swing between its outer zones and end near
where they began, however wide it is. Descriptive only, like the quiet phases,
whose sampling, periods and pooled effect are reused.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from tabulate import tabulate
from numpy.lib.stride_tricks import sliding_window_view

from fwbg.exploration.quiet import (
    LARGE_QUANTILE,
    PERIODS,
    QuietStudy,
    compare_groups,
    passes,
    phase_frame,
    spaced,
)


@dataclass(frozen=True)
class SwingRangeStudy:
    split: str
    window: int = 36
    zone: float = 0.3
    min_swings: int = 2
    max_drift: float = 0.75
    # Bars a break may stay outside before its return no longer counts as failed.
    return_bars: int = 6
    tests: int = 1

    def __post_init__(self) -> None:
        pd.Timestamp(self.split)
        if self.tests < 1:
            raise ValueError("the number of tests must be positive")


def range_frame(
    prices: pd.DataFrame, study: SwingRangeStudy, horizon: int
) -> pd.DataFrame:
    """Range state and breaks known at each close, plus the outcome after it."""
    n = study.window
    base = phase_frame(prices, QuietStudy(study.split, lookback=n), horizon)
    out = base[["scale", "move", "excursion", "end", "period"]].copy()
    high, low, close = (prices[c].to_numpy(dtype=np.float64) for c in "HLC")
    top = prices["H"].rolling(n).max().to_numpy()
    bottom = prices["L"].rolling(n).min().to_numpy()
    height = top - bottom

    swings = np.zeros(len(out), dtype=np.int64)
    if len(out) >= n:
        windows = sliding_window_view(close, n)
        edge = study.zone * height[n - 1 :, None]
        zones = (windows > top[n - 1 :, None] - edge).astype(int)
        zones -= windows < bottom[n - 1 :, None] + edge
        swings[n - 1 :] = _changes(zones)
    drift = np.abs(prices["C"].diff(n).to_numpy())
    out["swings"] = swings
    out["range"] = (swings >= study.min_swings) & (drift <= study.max_drift * height)

    in_range = out["range"].to_numpy()
    broken = np.zeros(len(out), dtype=np.int64)
    failed = np.zeros(len(out), dtype=np.int64)
    for j in np.flatnonzero(in_range[:-1]) + 1:
        upper, lower = top[j - 1], bottom[j - 1]
        broken[j] = int(close[j] > upper) - int(close[j] < lower)
        up, down = high[j] > upper, low[j] < lower
        if up == down:
            continue
        for i in range(j, min(j + study.return_bars, len(out))):
            if (low[i] < lower) if up else (high[i] > upper):
                break  # both edges gave way: no side failed
            if lower <= close[i] <= upper:
                failed[i] = 1 if up else -1
                break
    out["broken"], out["failed"] = broken, failed
    return out


def _changes(zones: np.ndarray) -> np.ndarray:
    """Per row, how often the visited outer zone (1 or -1) changes; 0 is between."""
    columns = np.arange(zones.shape[1])
    # Carry the last visited zone over the bars between the zones.
    last = np.maximum.accumulate(np.where(zones != 0, columns, 0), axis=1)
    carried = np.take_along_axis(zones, last, axis=1)
    changes: np.ndarray = np.count_nonzero(
        carried[:, 1:] * carried[:, :-1] == -1, axis=1
    )
    return changes


RANGE, BREAK, FAILED = (
    "large move after a range",
    "up after break up vs down",
    "up after failed break down vs up",
)
LABELS = {RANGE: "large", BREAK: "up", FAILED: "up"}


def _groups(data: pd.DataFrame) -> dict[str, tuple[pd.Series, pd.Series]]:
    return {
        RANGE: (data["range"], ~data["range"]),
        BREAK: (data["broken"] > 0, data["broken"] < 0),
        FAILED: (data["failed"] < 0, data["failed"] > 0),
    }


def analyze_swing_ranges(
    markets: Mapping[str, pd.DataFrame], study: SwingRangeStudy, horizon: int
) -> dict:
    """Rates of both groups and the pooled effect of each test, by period."""
    tables: dict[tuple[str, str], list[pd.DataFrame]] = {}
    for prices in markets.values():
        data = range_frame(prices, study, horizon)
        known = data["scale"].notna() & data["move"].notna()
        discovery = data["excursion"][known & (data["period"] == PERIODS[0])]
        data["large"] = data["excursion"] >= discovery.quantile(LARGE_QUANTILE)
        data["up"] = data["move"] > 0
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
    results: dict[str, dict] = {}
    groups: dict[str, dict] = {}
    for (name, period), parts in tables.items():
        label = LABELS[name]
        rows = pd.concat(parts)
        groups.setdefault(name, {})[period] = {
            key: {
                "count": len(side),
                "rate": float(side[label].mean()) if len(side) else None,
                "mean_move": float(side["move"].mean()) if len(side) else None,
            }
            for key, side in (
                ("first", rows[rows["first"]]),
                ("second", rows[~rows["first"]]),
            )
        }
        results.setdefault(name, {})[period] = compare_groups(
            parts, "first", label, 1.0, study.tests
        )
    for result in results.values():
        result["passes"] = passes(result)
    return {
        "analysis": "swing_range",
        "notice": "Descriptive: no fills, costs or P&L. Moves in units of the prior mean true range.",
        "study": asdict(study),
        "max_bars_forward": horizon,
        "symbols": sorted(markets),
        "groups": groups,
        "tests": results,
    }


def format_swing_ranges(result: dict) -> str:
    rows = []
    for name, test in result["tests"].items():
        for period in PERIODS:
            first, second = (
                result["groups"][name][period][k] for k in ("first", "second")
            )
            effect = test[period]
            rows.append(
                [
                    name,
                    period,
                    f"{first['count']}/{second['count']}",
                    first["rate"],
                    second["rate"],
                    effect["effect"],
                    effect["low"],
                    effect["high"],
                    f"{effect['same_sign']}/{effect['markets']}",
                    "yes" if test["passes"] else "",
                ]
            )
    headers = ["Test", "Period", "N", "Rate 1", "Rate 2", "Effect", "Low", "High"]
    table = tabulate(
        rows,
        headers=[*headers, "Markets", "Pass"],
        floatfmt=".3f",
        missingval="-",
    )
    return f"{result['notice']}\n\n{table}"
