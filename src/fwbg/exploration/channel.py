"""Parallel channels and the first close beyond one of their lines.

Both lines are tangents along the candle bodies, as for triangles, so every body
of the channel lies between them. After a break the study asks what comes first, target or stop,
without costs, and which features of a channel change that. Descriptive only.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numba import njit
from numpy.typing import NDArray

from fwbg.data.resample import resample_ohlcv
from fwbg.exploration.first_touch import first_touch
from fwbg.exploration.quiet import PERIODS, compare_groups, passes
from fwbg.exploration.triangle import _pairs, _tangent, _touches

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ChannelRule:
    min_bars: int = 20
    max_bars: int = 120
    # Height at the last bar against the height at the first.
    min_ratio: float = 0.75
    max_ratio: float = 4 / 3
    # Mean height in mean true ranges of the last ``scale_bars`` bars.
    min_height: float = 3.0
    scale_bars: int = 100
    # A line rests on turning points: the extreme body this many bars both ways.
    pivot_bars: int = 3
    # The two bodies a line rests on are this share of the length apart.
    apart: float = 0.5
    # Both lines are reached within this first part of the channel.
    early_share: float = 0.25
    # Separate touches of each line, as for triangles.
    touches: int = 2
    touch_share: float = 0.1
    touch_bars: int = 3
    # A break closes this many mean true ranges beyond the line.
    break_margin: float = 0.25


@njit(cache=False)
def _turning(values: FloatArray, bars: int) -> NDArray[np.bool_]:
    """Highest value from ``bars`` before to ``bars`` after."""
    out = np.zeros(len(values), dtype=np.bool_)
    for k in range(bars, len(values) - bars):
        out[k] = values[k] >= values[k - bars : k + bars + 1].max()
    return out


@njit(cache=False)
def _find_channels(
    close: FloatArray,
    top: FloatArray,
    bottom: FloatArray,
    high: FloatArray,
    low: FloatArray,
    scale: FloatArray,
    min_bars: int,
    max_bars: int,
    min_ratio: float,
    max_ratio: float,
    min_height: float,
    apart: float,
    early_share: float,
    touches: int,
    touch_share: float,
    touch_bars: int,
    pivot_bars: int,
    break_margin: float,
) -> tuple[NDArray[np.int64], FloatArray, NDArray[np.int64]]:
    """Per bar the longest channel ending there: its length (0: none), then
    value at that bar and slope of the upper and the lower line; and the line of
    the channel of the bar before that the close broke (0: none). A channel
    begins after the last break."""
    n = len(top)
    length = np.zeros(n, dtype=np.int64)
    shape = np.full((n, 4), np.nan)
    side = np.zeros(n, dtype=np.int64)
    mirrored = -bottom
    peak, trough = _turning(top, pivot_bars), _turning(mirrored, pivot_bars)
    last_break = -1
    for i in range(min_bars - 1, n):
        if i and length[i - 1]:
            upper_now = shape[i - 1, 0] + shape[i - 1, 1]
            lower_now = shape[i - 1, 2] + shape[i - 1, 3]
            margin = break_margin * scale[i - 1]
            if close[i] > upper_now + margin:
                side[i], last_break = 1, i
            elif close[i] < lower_now - margin:
                side[i], last_break = -1, i
        if not scale[i] > 0:
            continue
        for bars in range(min(max_bars, i - last_break), min_bars - 1, -1):
            start = i - bars + 1
            a, b = _tangent(top, start, i)
            c, d = _tangent(mirrored, start, i)
            if min(b - a, d - c) < apart * bars:
                continue
            # A turning point is known only ``pivot_bars`` later.
            if max(b, d) > i - pivot_bars:
                continue
            if not (peak[a] and peak[b] and trough[c] and trough[d]):
                continue
            if max(a, c) - start > early_share * bars:
                continue
            down = (top[b] - top[a]) / (b - a)
            up = (bottom[d] - bottom[c]) / (d - c)
            upper = top[a] + down * (np.arange(start, i + 1) - a)
            lower = bottom[c] + up * (np.arange(start, i + 1) - c)
            first, last = upper[0] - lower[0], upper[-1] - lower[-1]
            if first <= 0 or not min_ratio <= last / first <= max_ratio:
                continue
            height = (first + last) / 2
            if height < min_height * scale[i]:
                continue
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
            shape[i] = np.array([upper[-1], down, lower[-1], up])
            break
    return length, shape, side


def mean_true_range(prices: pd.DataFrame, rule: ChannelRule) -> pd.Series:
    high, low, close = (prices[c] for c in "HLC")
    previous = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous).abs(), (low - previous).abs()], axis=1
    ).max(axis=1)
    return true_range.rolling(rule.scale_bars, min_periods=rule.min_bars).mean()


def find_channels(prices: pd.DataFrame, rule: ChannelRule) -> pd.DataFrame:
    """Per bar the channel known at its close. ``kind`` is 1 rising, -1 falling
    and 0 sideways: it moved by less than half its height. ``break`` is the
    line of the channel of the bar before that this close crossed."""
    open_, high, low, close = (prices[c] for c in "OHLC")
    scale = mean_true_range(prices, rule)
    arrays = [
        values.to_numpy(dtype=np.float64)
        for values in (np.maximum(open_, close), np.minimum(open_, close), high, low)
    ]
    length, shape, side = _find_channels(
        close.to_numpy(dtype=np.float64),
        *arrays,
        scale.to_numpy(dtype=np.float64),
        rule.min_bars,
        rule.max_bars,
        rule.min_ratio,
        rule.max_ratio,
        rule.min_height,
        rule.apart,
        rule.early_share,
        rule.touches,
        rule.touch_share,
        rule.touch_bars,
        rule.pivot_bars,
        rule.break_margin,
    )
    out = pd.DataFrame(
        shape,
        index=prices.index,
        columns=["upper", "upper_slope", "lower", "lower_slope"],
    )
    out.insert(0, "length", length)
    slope = (out["upper_slope"] + out["lower_slope"]) / 2
    height = out["upper"] - out["lower"]
    moved = slope * (out["length"] - 1)
    out["kind"] = np.where(moved.abs() > height / 2, np.sign(moved), 0).astype(int)
    out["break"] = side
    return out


def channel_breaks(
    prices: pd.DataFrame, rule: ChannelRule, found: pd.DataFrame | None = None
) -> pd.DataFrame:
    """One row per close beyond a line of the channel of the bar before."""
    found = find_channels(prices, rule) if found is None else found
    bar = np.flatnonzero(found["break"].to_numpy())
    channel = found.iloc[bar - 1]
    return pd.DataFrame(
        {
            "bar": bar,
            "side": found["break"].to_numpy()[bar],
            "start": bar - channel["length"].to_numpy(),
            "kind": channel["kind"].to_numpy(),
            **{
                name: channel[name].to_numpy()
                for name in ("upper", "upper_slope", "lower", "lower_slope")
            },
        }
    )


def daily_bars(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily bars in which the few hours of a Sunday belong to Monday."""
    days = resample_ohlcv(prices, "DAY_1")
    monday = days.index + pd.to_timedelta((days.index.dayofweek == 6) * 1, unit="D")
    how = {"O": "first", "H": "max", "L": "min", "C": "last"}
    if "V" in days:
        how["V"] = "sum"
    merged = days.groupby(monday).agg(how)
    merged.attrs = days.attrs
    return merged


def channel_features(
    prices: pd.DataFrame,
    events: pd.DataFrame,
    rule: ChannelRule = ChannelRule(),
    impulse_bars: int = 20,
) -> pd.DataFrame:
    """Per break what was known about its channel at the bar before.

    ``confirmations`` counts the separate touches of the less touched line,
    ``crossings`` the closes that change side of the middle, ``height`` is in mean
    true ranges and ``impulse`` is the move before the channel in the same unit,
    positive in break direction. ``with_slope`` is 1 for a break in the direction
    of a rising or falling channel, 0 against it and NaN for a sideways one.
    """
    open_, high, low, close = (prices[c].to_numpy(dtype=np.float64) for c in "OHLC")
    top, bottom = np.maximum(open_, close), np.minimum(open_, close)
    scale = mean_true_range(prices, rule).to_numpy()
    rows = []
    for event in events.itertuples():
        span = slice(event.start, event.bar)
        steps = np.arange(event.start, event.bar) - (event.bar - 1)
        upper = event.upper + event.upper_slope * steps
        lower = event.lower + event.lower_slope * steps
        middle, height = (upper + lower) / 2, (upper - lower).mean()
        limit = rule.touch_share * height
        touches = [
            _touches(distance, beyond, limit, rule.touch_bars)
            for distance, beyond in (
                (upper - high[span], bottom[span] < middle),
                (low[span] - lower, top[span] > middle),
            )
        ]
        unit = scale[event.bar - 1]
        before = event.start - impulse_bars
        rows.append(
            {
                "length": event.bar - event.start,
                "confirmations": min(touches),
                "crossings": int((np.diff(close[span] > middle) != 0).sum()),
                "height": height / unit,
                "with_slope": float(event.kind == event.side) if event.kind else np.nan,
                "impulse": event.side * (close[event.start] - close[before]) / unit
                if before >= 0
                else np.nan,
            }
        )
    columns = "length confirmations crossings height with_slope impulse"
    return pd.DataFrame(rows, columns=columns.split())


def channel_trades(
    prices: pd.DataFrame, rule: ChannelRule, horizon: int
) -> pd.DataFrame:
    """What comes first after each break, for the break and for its reverse.

    The target is one channel height, the stop lies beyond the last swing against
    the break. A break during an earlier trade is skipped.
    """
    arrays = [prices[c].to_numpy(dtype=np.float64) for c in "OCHL"]
    open_, _, high, low = arrays
    events = channel_breaks(prices, rule)
    features = channel_features(prices, events, rule)
    rows, times, free = [], [], 0
    for event, known in zip(events.itertuples(), features.to_dict("records")):
        i, side = event.bar, event.side
        if i < free or i + horizon >= len(prices):
            continue
        recent = slice(i - max(3, known["length"] // 3), i + 1)
        stop = low[recent].min() if side > 0 else high[recent].max()
        risk = side * (open_[i + 1] - stop)
        target = event.upper - event.lower
        if risk <= 0:
            continue
        row, exit_bar = first_touch(arrays, i, side, target, risk, horizon)
        free = exit_bar
        row["edge"] = float(row["break_target"]) - float(row["reverse_target"])
        rows.append({**known, **row, "end": prices.index[i + horizon]})
        times.append(prices.index[i])
    columns = [*features.columns, "even_rate", "break_target", "break_stop"]
    columns += ["reverse_target", "reverse_stop", "edge", "end"]
    return pd.DataFrame(rows, index=pd.DatetimeIndex(times), columns=columns)


@dataclass(frozen=True)
class ChannelStudy:
    split: str
    # Tests in the whole family: seven questions on each timeframe.
    tests: int = 21

    def __post_init__(self) -> None:
        pd.Timestamp(self.split)
        if self.tests < 1:
            raise ValueError("the number of tests must be positive")


BASE = "target first: break vs reverse trade"
# Question: feature whose upper half is compared with its lower half.
FEATURES = {
    "edge of the break: long vs short channels": "length",
    "edge of the break: more vs fewer touches of each line": "confirmations",
    "edge of the break: more vs fewer crossings of the middle": "crossings",
    "edge of the break: high vs low channels": "height",
    "edge of the break: with vs against the slope": "with_slope",
    "edge of the break: strong vs weak move before the channel": "impulse",
}


def analyze_channels(
    markets: Mapping[str, pd.DataFrame], study: ChannelStudy, horizon: int
) -> dict:
    """Rates of both groups and the pooled effect of each question, by period.

    Each market is split at its own median of the discovery period.
    """
    rule, split = ChannelRule(), pd.Timestamp(study.split)
    tables: dict[tuple[str, str], list[pd.DataFrame]] = {}
    for prices in markets.values():
        trades = channel_trades(prices, rule, horizon)
        periods = {
            PERIODS[0]: trades[trades["end"] < split],
            PERIODS[1]: trades[trades.index >= split],
        }
        medians = periods[PERIODS[0]][list(FEATURES.values())].median()
        for period, part in periods.items():
            tables.setdefault((BASE, period), []).append(_pairs(part))
            for name, feature in FEATURES.items():
                cut = 0.5 if feature == "with_slope" else medians[feature]
                # Without a discovery median the market has no halves.
                known = part[part[feature].notna() & pd.notna(cut)]
                tables.setdefault((name, period), []).append(
                    pd.DataFrame(
                        {
                            "first": known[feature] > cut,
                            "value": known["edge"],
                            "stop": known["break_stop"].astype(float),
                        }
                    )
                )
    tests: dict[str, dict] = {}
    groups: dict[str, dict] = {}
    for (name, period), parts in tables.items():
        rows = pd.concat(parts)
        groups.setdefault(name, {})[period] = {
            key: {
                "count": len(part),
                "rate": float(part["value"].mean()) if len(part) else None,
                "stop_rate": float(part["stop"].mean()) if len(part) else None,
            }
            for key, part in (
                ("first", rows[rows["first"].astype(bool)]),
                ("second", rows[~rows["first"].astype(bool)]),
            )
        }
        tests.setdefault(name, {})[period] = compare_groups(
            parts, "first", "value", 1.0, study.tests
        )
    for result in tests.values():
        result["passes"] = passes(result)
    return {
        "analysis": "channel",
        "notice": "Descriptive: first touch of target or stop without costs; no P&L.",
        "study": {**asdict(study), "rule": asdict(rule)},
        "max_bars_forward": horizon,
        "symbols": sorted(markets),
        "groups": groups,
        "tests": tests,
    }
