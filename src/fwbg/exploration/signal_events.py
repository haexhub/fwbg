"""Descriptive price changes following externally timestamped signal events."""

from __future__ import annotations

import csv
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

_FULL_TIMESTAMP = re.compile(
    r"\A\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}"
    r"(?::\d{2}(?:\.\d{1,9})?)?"
    r"(?:[Zz]|[+](?:0\d|1\d|2[0-3]):?[0-5]\d|"
    r"-(?:0\d|1\d|2[0-3]):?[0-5]\d)?\Z"
)


def _utc_naive(value: object, *, timezone: str | None, field: str) -> pd.Timestamp:
    """Normalize one timestamp to naive UTC, matching market-bar indexes."""
    if not isinstance(value, str) or not _FULL_TIMESTAMP.fullmatch(value.strip()):
        raise ValueError(
            f"invalid {field} timestamp {value!r}; expected a full date and time"
        )
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid {field} timestamp {value!r}") from exc
    if pd.isna(stamp):
        raise ValueError(f"invalid {field} timestamp {value!r}")
    if stamp.tzinfo is None:
        if not timezone:
            raise ValueError(
                f"{field} timestamps must include a UTC offset or use --signal-timezone"
            )
        try:
            stamp = stamp.tz_localize(
                ZoneInfo(timezone), ambiguous="raise", nonexistent="raise"
            )
        except (ValueError, TypeError, ZoneInfoNotFoundError) as exc:
            raise ValueError(
                f"cannot interpret {field} timestamp {value!r} in {timezone}"
            ) from exc
    elif timezone:
        raise ValueError(f"{field} timezone cannot be combined with --signal-timezone")
    return stamp.tz_convert("UTC").tz_localize(None)


def load_signal_events(
    path: str,
    *,
    timezone: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Load pre-cutoff `timestamp,direction[,event_id][,group]` rows only.

    Input timestamps must be ordered. Once the first timestamp at or beyond the
    exclusive cutoff is reached, the reader stops without inspecting later rows.
    """
    try:
        source = open(path, newline="", encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"cannot read signal file {path}: {exc}") from exc
    timestamps: list[pd.Timestamp] = []
    event_ids: list[str] = []
    directions: list[str] = []
    groups: list[str | None] = []
    cutoff = pd.Timestamp(end_date) if end_date else None
    start = pd.Timestamp(start_date) if start_date else None
    previous_timestamp: pd.Timestamp | None = None
    seen_ids: set[str] = set()
    try:
        with source:
            reader = csv.DictReader(source)
            headers = reader.fieldnames or []
            if len(headers) != len(set(headers)):
                raise ValueError("signal file has duplicate column names")
            required = {"timestamp", "direction"}
            missing = required - set(headers)
            if missing:
                raise ValueError(
                    f"signal file requires columns: {', '.join(sorted(missing))}"
                )
            for row_number, row in enumerate(reader, start=2):
                timestamp = _utc_naive(
                    row.get("timestamp"), timezone=timezone, field="signal"
                )
                if previous_timestamp is not None and timestamp == previous_timestamp:
                    raise ValueError("signal timestamps must be unique")
                if previous_timestamp is not None and timestamp < previous_timestamp:
                    raise ValueError("signal timestamps must be strictly increasing")
                previous_timestamp = timestamp
                if cutoff is not None and timestamp >= cutoff:
                    break
                if start is not None and timestamp < start:
                    continue
                direction = (row.get("direction") or "").strip().lower()
                if direction not in {"long", "short", "neutral"}:
                    raise ValueError(f"unsupported signal direction: {direction!r}")
                event_id = row.get("event_id") or str(row_number - 1)
                if event_id in seen_ids:
                    raise ValueError("signal event_id values must be unique")
                seen_ids.add(event_id)
                timestamps.append(timestamp)
                event_ids.append(event_id)
                directions.append(direction)
                group = row.get("group")
                group = group.strip() if group is not None else ""
                if "group" in headers and not group:
                    raise ValueError(f"empty signal group on row {row_number}")
                groups.append(group or None)
    except (csv.Error, UnicodeError) as exc:
        raise ValueError(f"cannot parse signal file {path}: {exc}") from exc
    index = pd.DatetimeIndex(timestamps)
    return pd.DataFrame(
        {"event_id": event_ids, "direction": directions, "group": groups},
        index=index,
    ).rename_axis("signal_timestamp_utc")


def analyze_signal_events(
    bars: pd.DataFrame,
    events: pd.DataFrame,
    *,
    horizon: int,
    end_date: str | None = None,
    sign_permutations: int = 0,
    permutation_seed: int = 0,
) -> dict:
    """Describe direction-adjusted open-to-close movement for fixed bar windows.

    The horizon includes the first eligible bar. No execution assumptions are
    made; event observations are descriptive price changes only.
    """
    if horizon < 1:
        raise ValueError("event horizon must be positive")
    if sign_permutations < 0:
        raise ValueError("sign permutation count cannot be negative")
    if not isinstance(bars.index, pd.DatetimeIndex):
        raise ValueError("market bars require a datetime index")
    if bars.index.tz is not None:
        raise ValueError(
            "market bar timestamps must use the loader's naive UTC convention"
        )
    if not bars.index.is_monotonic_increasing or not bars.index.is_unique:
        raise ValueError("market bars require unique ordered timestamps")
    if not {"O", "H", "L", "C"}.issubset(bars.columns):
        raise ValueError("signal event analysis requires observed OHLC columns")
    ohlc = bars[["O", "H", "L", "C"]].to_numpy(dtype=float)
    if not np.isfinite(ohlc).all() or (ohlc <= 0).any():
        raise ValueError("signal event analysis requires finite positive OHLC prices")
    if (bars["H"] < bars[["O", "C"]].max(axis=1)).any() or (
        bars["L"] > bars[["O", "C"]].min(axis=1)
    ).any():
        raise ValueError("open and close must lie inside the bar range")

    cutoff = pd.Timestamp(end_date) if end_date else None
    rows = []
    bars_index = bars.index
    comparison_index = bars_index.as_unit("ns")
    for signal_time, event in events.iterrows():
        if cutoff is not None and signal_time >= cutoff:
            continue
        start = int(comparison_index.searchsorted(signal_time, side="left"))
        row = {
            "event_id": str(event["event_id"]),
            "signal_timestamp_utc": signal_time.isoformat(),
            "direction": str(event["direction"]),
            "group": (
                str(event["group"])
                if "group" in events.columns and pd.notna(event["group"])
                else None
            ),
            "start_bar_timestamp_utc": None,
            "start_open": None,
            "end_bar_timestamp_utc": None,
            "end_close": None,
            "raw_price_change": None,
            "direction_adjusted_change": None,
            "raw_return_pct": None,
            "direction_adjusted_return_pct": None,
        }
        if start >= len(bars_index):
            row["status"] = "no_eligible_bar"
        elif start + horizon > len(bars_index):
            row["status"] = "incomplete_horizon"
            row["start_bar_timestamp_utc"] = bars_index[start].isoformat()
        else:
            end = start + horizon - 1
            start_open = float(bars["O"].iloc[start])
            end_close = float(bars["C"].iloc[end])
            raw_change = end_close - start_open
            raw_return_pct = (end_close / start_open - 1.0) * 100.0
            sign = {"long": 1.0, "short": -1.0, "neutral": None}[event["direction"]]
            row.update(
                status="included",
                start_bar_timestamp_utc=bars_index[start].isoformat(),
                start_open=start_open,
                end_bar_timestamp_utc=bars_index[end].isoformat(),
                end_close=end_close,
                raw_price_change=raw_change,
                direction_adjusted_change=(
                    raw_change * sign if sign is not None else None
                ),
                raw_return_pct=raw_return_pct,
                direction_adjusted_return_pct=(
                    raw_return_pct * sign if sign is not None else None
                ),
            )
        rows.append(row)

    observations = pd.DataFrame(rows)
    summaries = {}
    for direction in ("long", "short", "neutral"):
        value_column = (
            "raw_price_change"
            if direction == "neutral"
            else "direction_adjusted_change"
        )
        selected = (
            observations[
                (observations["direction"] == direction)
                & (observations["status"] == "included")
            ][value_column]
            .dropna()
            .astype(float)
            if not observations.empty
            else pd.Series(dtype=float)
        )
        summaries[direction] = {
            "count": int(selected.count()),
            "mean": float(selected.mean()) if len(selected) else None,
            "median": float(selected.median()) if len(selected) else None,
            "std": float(selected.std(ddof=1)) if len(selected) > 1 else None,
        }
        return_column = (
            "raw_return_pct"
            if direction == "neutral"
            else "direction_adjusted_return_pct"
        )
        selected_returns = (
            observations[
                (observations["direction"] == direction)
                & (observations["status"] == "included")
            ][return_column]
            .dropna()
            .astype(float)
            if not observations.empty
            else pd.Series(dtype=float)
        )
        summaries[direction]["mean_return_pct"] = (
            float(selected_returns.mean()) if len(selected_returns) else None
        )
        summaries[direction]["median_return_pct"] = (
            float(selected_returns.median()) if len(selected_returns) else None
        )
    excluded = {
        status: int((observations["status"] == status).sum())
        if not observations.empty
        else 0
        for status in ("no_eligible_bar", "incomplete_horizon")
    }
    result = {
        "analysis": "descriptive_signal_event",
        "horizon_bars_including_start": horizon,
        "notice": "Descriptive event evidence only; no fills, costs, sizing, P&L, or tradable performance.",
        "event_count": int(len(observations)),
        "included_count": int((observations["status"] == "included").sum())
        if not observations.empty
        else 0,
        "excluded": excluded,
        "summaries": summaries,
        "events": rows,
    }
    group_names = sorted({row["group"] for row in rows if row["group"] is not None})
    if group_names:
        group_summaries = {}
        for group in group_names:
            group_rows = [row for row in rows if row["group"] == group]
            group_summary = {}
            for direction in ("long", "short", "neutral"):
                value_key = (
                    "raw_price_change"
                    if direction == "neutral"
                    else "direction_adjusted_change"
                )
                selected = [
                    float(row[value_key])
                    for row in group_rows
                    if row["direction"] == direction
                    and row["status"] == "included"
                    and row[value_key] is not None
                ]
                return_key = (
                    "raw_return_pct"
                    if direction == "neutral"
                    else "direction_adjusted_return_pct"
                )
                selected_returns = [
                    float(row[return_key])
                    for row in group_rows
                    if row["direction"] == direction
                    and row["status"] == "included"
                    and row[return_key] is not None
                ]
                group_summary[direction] = {
                    "count": len(selected),
                    "mean": float(np.mean(selected)) if selected else None,
                    "median": float(np.median(selected)) if selected else None,
                    "std": float(np.std(selected, ddof=1))
                    if len(selected) > 1
                    else None,
                    "mean_return_pct": (
                        float(np.mean(selected_returns)) if selected_returns else None
                    ),
                    "median_return_pct": (
                        float(np.median(selected_returns)) if selected_returns else None
                    ),
                }
            group_summaries[group] = group_summary
        result["group_summaries"] = group_summaries
    if sign_permutations:
        result["sign_permutation"] = _sign_permutation_test(
            rows, sign_permutations, permutation_seed
        )
    return result


def _sign_permutation_test(rows: list[dict], count: int, seed: int) -> dict:
    """Shuffle directional labels over fixed event changes, preserving counts."""
    directional = [
        row
        for row in rows
        if row["status"] == "included" and row["direction"] in {"long", "short"}
    ]
    changes = np.asarray([row["raw_price_change"] for row in directional], dtype=float)
    signs = np.asarray(
        [1.0 if row["direction"] == "long" else -1.0 for row in directional]
    )
    if not len(changes) or np.unique(signs).size < 2:
        return {
            "count": len(changes),
            "long_count": int((signs == 1).sum()),
            "short_count": int((signs == -1).sum()),
            "permutations": count,
            "seed": seed,
            "exchangeability_assumption": (
                "Conditional on the observed long/short counts, directional labels "
                "are exchangeable across included events under the null."
            ),
            "observed_mean": None,
            "upper_tail_p_value": None,
            "status": "requires both long and short events",
        }
    observed = float(np.mean(changes * signs))
    # Batch the draws to keep memory bounded for large event populations.
    rng = np.random.default_rng(seed)
    at_least_observed = 0
    completed = 0
    while completed < count:
        batch_size = min(4096, count - completed)
        permutations = np.asarray(
            [rng.permutation(signs) for _ in range(batch_size)], dtype=float
        )
        null_means = (permutations * changes).mean(axis=1)
        at_least_observed += int(np.count_nonzero(null_means >= observed))
        completed += batch_size
    return {
        "count": len(changes),
        "long_count": int((signs == 1).sum()),
        "short_count": int((signs == -1).sum()),
        "permutations": count,
        "seed": seed,
        "exchangeability_assumption": (
            "Conditional on the observed long/short counts, directional labels are "
            "exchangeable across included events under the null."
        ),
        "observed_mean": observed,
        "upper_tail_p_value": (at_least_observed + 1) / (count + 1),
        "status": "ok",
    }
