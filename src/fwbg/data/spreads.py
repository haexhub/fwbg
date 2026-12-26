"""Bid-ask spreads measured per year and hour of the day.

One fixed spread for a whole history overstates the cost of liquid hours and of
years with lower prices. The download therefore stores the median spread per year
and New York hour in the data file's ``.quality.json``, and the simulator charges
each trade the value of the hour it is filled in.

New York hours follow the US session and the daily rollover through daylight
saving time. Index timestamps are read as UTC, like everywhere in the engine.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fwbg.data.resample import bar_timing

log = logging.getLogger(__name__)

PROFILE_KEY = "spread_profile"
PROFILE_TIMEZONE = "America/New_York"
MIN_BARS_PER_HOUR = 20


@dataclass(frozen=True)
class SpreadProfile:
    """Median spread in price units per year: one value per hour and one for all hours.

    An hour with too few bars is NaN and takes the year's all-hours value.
    """

    hourly: Mapping[int, tuple[float, ...]]
    all_hours: Mapping[int, float]

    def lookup(self, times: pd.DatetimeIndex, fallback: float) -> np.ndarray:
        """Spread at each of *times*; *fallback* for years without a measurement."""
        local = _local(times)
        years, hours = np.asarray(local.year), np.asarray(local.hour)
        out = np.full(len(times), float(fallback))
        for year, overall in self.all_hours.items():
            rows = years == year
            values = np.asarray(self.hourly[year], dtype=np.float64)[hours[rows]]
            out[rows] = np.where(np.isfinite(values), values, overall)
        return out

    def scaled(self, factor: float) -> SpreadProfile:
        """The profile with every spread multiplied by *factor* (cost-stress runs)."""
        return SpreadProfile(
            {
                year: tuple(v * factor for v in values)
                for year, values in self.hourly.items()
            },
            {year: value * factor for year, value in self.all_hours.items()},
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON form; an hour without a value is null."""
        return {
            "timezone": PROFILE_TIMEZONE,
            "years": {
                str(year): {
                    "all": self.all_hours[year],
                    "hours": [v if np.isfinite(v) else None for v in values],
                }
                for year, values in self.hourly.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SpreadProfile:
        """Inverse of :meth:`to_dict`; raises ``ValueError`` for anything else."""
        try:
            if data["timezone"] != PROFILE_TIMEZONE:
                raise ValueError(f"unsupported time zone {data['timezone']!r}")
            hourly, all_hours = {}, {}
            for year, entry in data["years"].items():
                values = tuple(
                    np.nan if v is None else float(v) for v in entry["hours"]
                )
                overall = float(entry["all"])
                measured = [v for v in values if not np.isnan(v)]
                if len(values) != 24 or not all(
                    0 < v < np.inf for v in [overall, *measured]
                ):
                    raise ValueError(f"year {year} needs 24 hours of positive spreads")
                hourly[int(year)], all_hours[int(year)] = values, overall
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"not a spread profile: {exc!r}") from exc
        return cls(hourly, all_hours)


def _local(times: pd.DatetimeIndex) -> pd.DatetimeIndex:
    utc = times.tz_localize("UTC") if times.tz is None else times
    return utc.tz_convert(PROFILE_TIMEZONE)


def measure_spread_profile(
    times: pd.DatetimeIndex, spreads: np.ndarray
) -> SpreadProfile | None:
    """Profile of the spreads quoted at *times*; None without a positive spread."""
    local = _local(times)
    frame = pd.DataFrame(
        {
            "year": local.year,
            "hour": local.hour,
            "spread": np.asarray(spreads, dtype=np.float64),
        }
    )
    frame = frame[np.isfinite(frame["spread"]) & (frame["spread"] > 0)]
    if frame.empty:
        return None
    hourly, all_hours = {}, {}
    for year, bars in frame.groupby("year"):
        grouped = bars.groupby("hour")["spread"]
        medians = grouped.median().where(grouped.size() >= MIN_BARS_PER_HOUR)
        hourly[int(year)] = tuple(float(v) for v in medians.reindex(range(24)))
        all_hours[int(year)] = float(bars["spread"].median())
    return SpreadProfile(hourly, all_hours)


def percentile_spread(bid: pd.DataFrame, ask: pd.DataFrame) -> float:
    """Fixed spread of a file: 90th percentile of the closing spread, 0 when unknown."""
    gap = ask["close"].to_numpy() - bid["close"].to_numpy()
    gap = gap[np.isfinite(gap) & (gap >= 0)]
    return float(np.percentile(gap, 90)) if gap.size else 0.0


def opening_spread_profile(
    times: pd.DatetimeIndex, bid: pd.DataFrame, ask: pd.DataFrame
) -> dict[str, Any] | None:
    """Profile of the opening quotes, where trades are filled, over the traded bars."""
    gap = ask["open"].to_numpy() - bid["open"].to_numpy()
    if "volume" in bid.columns:
        gap = np.where(bid["volume"].to_numpy() > 0, gap, np.nan)
    profile = measure_spread_profile(times, gap)
    return profile.to_dict() if profile else None


def load_spread_profile(csv_path: str | Path) -> SpreadProfile | None:
    """The profile stored beside *csv_path*; None when there is none or it is unusable.

    A report older than the data file describes a file that was replaced since.
    """
    path = Path(csv_path).with_suffix(".quality.json")
    try:
        if path.stat().st_mtime < Path(csv_path).stat().st_mtime:
            log.warning("%s: older than its data file, using the fixed spread", path)
            return None
        data = json.loads(path.read_text())
        stored = data.get(PROFILE_KEY)
        return SpreadProfile.from_dict(stored) if stored else None
    except FileNotFoundError:
        return None
    except (OSError, ValueError, AttributeError) as exc:
        log.warning("%s: spread profile ignored, using the fixed spread: %s", path, exc)
        return None


def entry_spreads(ctx: Any, df: pd.DataFrame, entry_delay: int = 1) -> np.ndarray:
    """Spread charged to a trade signalled at each bar of *df*.

    With ``entry_delay=1`` the fill is at the next bar's open; the last bar has no
    successor and uses its own time. With 0 it is at the signal bar's close: the next
    bar's open when that follows at once, else (weekend, session break) the signal
    bar's own time. Both are hours in which bars open, so the profile covers them on
    every timeframe. Without a measured profile every bar gets ``ctx.spread``.
    """
    profile = getattr(ctx, "spread_profile", None)
    if not isinstance(profile, SpreadProfile) or len(df) == 0:
        return np.full(len(df), float(ctx.spread))
    fills = df.index[1:].append(df.index[-1:])
    if entry_delay == 0:
        length, _ = bar_timing(df)
        fills = fills.where(fills - df.index == length, df.index)
    return profile.lookup(fills, ctx.spread)
