"""Which sideways phases announce a large move? A walk-forward filter.

A model ranks bars inside sideways phases by the chance that a large move
starts within the horizon. Only its strongest calls count, always in a year it
has not seen. A model that knows nothing but recent volatility is the yardstick
for whether the phase itself adds anything. Descriptive only: no direction, no
trades.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from tabulate import tabulate

from fwbg.exploration.quiet import (
    BOOTSTRAP_DRAWS,
    LARGE_QUANTILE,
    QuietStudy,
    phase_frame,
    spaced,
)
from fwbg.exploration.swing_range import SwingRangeStudy, range_frame

MIN_LIFT = 1.5
MIN_HALF_LIFT = 1.25
MIN_MARKET_SHARE = 2 / 3
MIN_TRAIN_ROWS = 2000


@dataclass(frozen=True)
class PhaseFilterStudy:
    # Reported halves: test years before and from this date.
    split: str
    windows: tuple[int, ...] = (36, 72, 144)
    first_test_year: int = 2014
    selected_share: float = 0.1
    tests: int = 1

    def __post_init__(self) -> None:
        pd.Timestamp(self.split)
        if self.tests < 1:
            raise ValueError("the number of tests must be positive")


def feature_groups(study: PhaseFilterStudy) -> dict[str, list[str]]:
    shape = ["phase_length", "failed_recently", "bars_since_edge"]
    for n in study.windows:
        shape += [f"{c}_{n}" for c in ("swings", "drift", "height", "position")]
    return {
        "volatility": ["tr_5_24", "tr_24_120", "tr_120_250", "last_move"],
        "shape": shape,
        "calendar": ["hour", "weekday", "day", "month"],
        "other markets": ["others_active", "others_breaking"],
    }


def market_frame(
    prices: pd.DataFrame, study: PhaseFilterStudy, horizon: int
) -> pd.DataFrame:
    """Features of one market known at each close, and the outcome after it."""
    base = phase_frame(prices, QuietStudy(study.split), horizon)
    out = base[["scale", "excursion", "end"]].copy()
    close = prices["C"]
    previous = close.shift(1)
    true_range = np.maximum(prices["H"], previous) - np.minimum(prices["L"], previous)
    mean = {n: true_range.rolling(n).mean() for n in (5, 24, 120, 250)}
    for a, b in ((5, 24), (24, 120), (120, 250)):
        out[f"tr_{a}_{b}"] = mean[a] / mean[b]
    out["last_move"] = close.diff(3).abs() / mean[120]
    out["active"] = mean[5] / mean[120]

    out["phase_length"] = 0
    out["breaking"] = 0.0
    for n in study.windows:
        ranges = range_frame(prices, SwingRangeStudy(study.split, window=n), horizon)
        top, bottom = prices["H"].rolling(n).max(), prices["L"].rolling(n).min()
        height = (top - bottom).where(top > bottom)
        out[f"swings_{n}"] = ranges["swings"]
        out[f"drift_{n}"] = close.diff(n) / height
        out[f"height_{n}"] = height / mean[250] / np.sqrt(n)
        out[f"position_{n}"] = (close - bottom) / height
        out.loc[ranges["range"], "phase_length"] = n
        if n == study.windows[0]:
            out["failed_recently"] = ranges["failed"].abs().rolling(12).sum()
            out["breaking"] = ranges["broken"].abs().rolling(6).max()
            at_edge = (prices["H"] >= top) | (prices["L"] <= bottom)
            bars = pd.Series(np.arange(len(out)), out.index, dtype=float)
            out["bars_since_edge"] = bars - bars.where(at_edge).ffill()
    index = pd.DatetimeIndex(prices.index)
    out["hour"], out["weekday"] = index.hour, index.weekday
    out["day"], out["month"] = index.day, index.month
    return out


def _all_rows(
    markets: Mapping[str, pd.DataFrame], study: PhaseFilterStudy, horizon: int
) -> pd.DataFrame:
    """Every usable bar inside a phase, all markets, ordered by time."""
    frames = {
        s: market_frame(p, study, horizon).assign(bar=np.arange(len(p)))
        for s, p in markets.items()
    }
    for source, target in (
        ("active", "others_active"),
        ("breaking", "others_breaking"),
    ):
        wide = pd.DataFrame({s: f[source] for s, f in frames.items()})
        for symbol, frame in frames.items():
            others = wide.drop(columns=symbol).mean(axis=1)
            frame[target] = others.reindex(frame.index)
    rows = pd.concat([f.assign(symbol=s) for s, f in frames.items()])
    rows = rows.rename_axis("time").reset_index()
    ready = (
        rows["scale"].notna() & rows["excursion"].notna() & rows["tr_120_250"].notna()
    )
    rows = rows[ready & (rows["phase_length"] > 0)]
    return rows.sort_values(["time", "symbol"], ignore_index=True)


def _fit(rows: pd.DataFrame, columns: list[str], label: pd.Series):
    model = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=200,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=0,
    )
    values = rows[columns].to_numpy(dtype=np.float64, copy=True)
    # A single market has no others; scikit-learn cannot bin an empty column.
    values[:, np.isnan(values).all(axis=0)] = 0.0
    return model.fit(values, label.to_numpy())


def walk_forward(
    rows: pd.DataFrame, study: PhaseFilterStudy
) -> tuple[pd.DataFrame, dict[str, list[float]]]:
    """Calls for each test year, and the hit rate left when a group is shuffled.

    For year Y the model learns from outcomes complete before Y-1, the
    threshold for its strongest calls comes from Y-1, and Y is only judged.
    """
    groups = feature_groups(study)
    columns = [c for group in groups.values() for c in group]
    models = {"full": columns, "volatility": groups["volatility"]}
    rng = np.random.default_rng(0)
    parts, shuffled = [], {name: [0.0, 0.0] for name in groups}
    for year in range(study.first_test_year, rows["time"].max().year + 1):
        starts = [pd.Timestamp(year=y, month=1, day=1) for y in (year - 1, year)]
        train = rows[rows["end"] < starts[0]]
        tune = rows[(rows["time"] >= starts[0]) & (rows["end"] < starts[1])]
        test = rows[rows["time"].dt.year == year].copy()
        if len(train) < MIN_TRAIN_ROWS or tune.empty or test.empty:
            continue
        # A market is judged once its own past defines what large means there.
        limits = train.groupby("symbol")["excursion"].quantile(LARGE_QUANTILE)
        test = test[test["symbol"].isin(limits.index)]
        if test.empty:
            continue
        test["hit"] = test["excursion"] >= test["symbol"].map(limits)
        label = train["excursion"] >= train["symbol"].map(limits)
        for name, used in models.items():
            model = _fit(train, used, label)
            scores = [
                model.predict_proba(part[used].to_numpy(dtype=np.float64))[:, 1]
                for part in (tune, test)
            ]
            limit = np.quantile(scores[0], 1 - study.selected_share)
            test[name] = scores[1] > limit
            if name != "full":
                continue
            for group, members in groups.items():
                mixed = test[used].copy()
                order = rng.permutation(len(mixed))
                mixed[members] = mixed[members].to_numpy()[order]
                score = model.predict_proba(mixed.to_numpy(dtype=np.float64))[:, 1]
                shuffled[group][0] += float(test["hit"][score > limit].sum())
                shuffled[group][1] += float((score > limit).sum())
        parts.append(test[["time", "symbol", "bar", "phase_length", "hit", *models]])
    if not parts:
        raise ValueError("no test year has enough earlier data")
    return pd.concat(parts, ignore_index=True), shuffled


def _lift(calls: pd.DataFrame, model: str) -> float | None:
    chosen = calls.loc[calls[model], "hit"]
    base = calls["hit"].mean()
    return float(chosen.mean() / base) if len(chosen) and base > 0 else None


def _hit_rate(calls: pd.DataFrame, model: str) -> float | None:
    chosen = calls.loc[calls[model], "hit"]
    return float(chosen.mean()) if len(chosen) else None


def _intervals(calls: pd.DataFrame, tests: int) -> dict[str, list]:
    """Redraw calendar quarters for all markets together."""
    quarter = pd.factorize(calls["time"].dt.to_period("Q"))[0]
    count = quarter.max() + 1

    def per_quarter(values: pd.Series) -> np.ndarray:
        return np.bincount(quarter, weights=values.astype(float), minlength=count)

    draws = np.random.default_rng(0).multinomial(
        count, np.full(count, 1 / count), BOOTSTRAP_DRAWS
    )
    # A draw of quarters without any hit has no lift.
    draws = draws[draws @ per_quarter(calls["hit"]) > 0]
    if not len(draws):
        return {k: [None, None] for k in ("full", "volatility", "gain")}
    base = (draws @ per_quarter(calls["hit"])) / (draws @ np.bincount(quarter))
    lifts = {}
    for model in ("full", "volatility"):
        hits = draws @ per_quarter(calls[model] & calls["hit"])
        lifts[model] = hits / np.maximum(draws @ per_quarter(calls[model]), 1) / base
    lifts["gain"] = lifts["full"] - lifts["volatility"]
    tail = 0.05 / tests / 2
    out = {k: np.quantile(v, [tail, 1 - tail]).tolist() for k, v in lifts.items()}
    for model in ("full", "volatility"):
        if not calls[model].any():
            out[model] = out["gain"] = [None, None]
    return out


def analyze_phase_filter(
    markets: Mapping[str, pd.DataFrame], study: PhaseFilterStudy, horizon: int
) -> dict:
    calls, shuffled = walk_forward(_all_rows(markets, study, horizon), study)
    base = float(calls["hit"].mean())
    intervals = _intervals(calls, study.tests)
    split = pd.Timestamp(study.split)
    halves = {
        "before": calls[calls["time"] < split],
        "from": calls[calls["time"] >= split],
    }
    by_market = {s: _lift(part, "full") for s, part in calls.groupby("symbol")}
    by_year = {
        int(y): {"calls": int(part["full"].sum()), "lift": _lift(part, "full")}
        for y, part in calls.groupby(calls["time"].dt.year)
    }
    by_length = {
        int(n): {
            "bars": len(part),
            "calls": int(part["full"].sum()),
            "lift": _lift(part, "full"),
        }
        for n, part in calls.groupby("phase_length")
    }
    models: dict[str, dict[str, Any]] = {
        name: {
            "calls": int(calls[name].sum()),
            "hit_rate": _hit_rate(calls, name),
            "lift": _lift(calls, name),
            "interval": intervals[name],
            "halves": {key: _lift(part, name) for key, part in halves.items()},
        }
        for name in ("full", "volatility")
    }
    full = models["full"]
    judged = [lift for lift in by_market.values() if lift is not None]
    better = sum(lift > 1 for lift in judged)
    finds = bool(
        full["lift"] is not None
        and full["lift"] >= MIN_LIFT
        and full["interval"][0] > 1
        and all(h is not None and h >= MIN_HALF_LIFT for h in full["halves"].values())
        and better >= MIN_MARKET_SHARE * len(judged)
    )
    return {
        "analysis": "phase_filter",
        "notice": "Descriptive: chance of a large move in either direction. No direction, fills, costs or P&L.",
        "study": asdict(study),
        "max_bars_forward": horizon,
        "symbols": sorted(markets),
        "bars_judged": len(calls),
        "base_rate": base,
        "models": models,
        "gain_interval": intervals["gain"],
        "tests": {
            "filter finds phases before large moves": finds,
            "phase adds to volatility": bool(finds)
            and intervals["gain"][0] is not None
            and intervals["gain"][0] > 0,
        },
        "markets_above_base": [better, len(judged)],
        "by_market": by_market,
        "by_year": by_year,
        "by_phase_length": by_length,
        "hit_rate_with_group_shuffled": {
            group: hits / count if count else None
            for group, (hits, count) in shuffled.items()
        },
        "calls": _call_list(calls, horizon),
    }


def _call_list(calls: pd.DataFrame, horizon: int) -> list[dict]:
    """The strongest calls, one per market and horizon, hits and misses alike."""
    chosen = []
    for symbol, part in calls.groupby("symbol"):
        bars = part["bar"].to_numpy()
        # One entry per bar of the market, so that the gap is counted in bars.
        called = np.zeros(bars.max() + 1, dtype=bool)
        called[bars[part["full"].to_numpy(dtype=bool)]] = True
        for bar in spaced(called, horizon):
            row = part.iloc[np.searchsorted(bars, bar)]
            chosen.append(
                {
                    "symbol": symbol,
                    "time": str(row["time"]),
                    "phase_length": int(row["phase_length"]),
                    "hit": bool(row["hit"]),
                }
            )
    return chosen


def format_phase_filter(result: dict) -> str:
    models = [
        [
            name,
            m["calls"],
            m["hit_rate"],
            result["base_rate"],
            m["lift"],
            *m["interval"],
            *m["halves"].values(),
        ]
        for name, m in result["models"].items()
    ]
    head = [
        "Model",
        "Calls",
        "Hit rate",
        "Base",
        "Lift",
        "Low",
        "High",
        "Before",
        "From",
    ]
    years = [[y, v["calls"], v["lift"]] for y, v in result["by_year"].items()]
    lengths = [
        [n, v["bars"], v["calls"], v["lift"]]
        for n, v in result["by_phase_length"].items()
    ]
    better, judged = result["markets_above_base"]
    hits = [c["hit"] for c in result["calls"]]
    return "\n\n".join(
        [
            result["notice"],
            tabulate(models, headers=head, floatfmt=".3f", missingval="-"),
            f"Gain over volatility, interval: {result['gain_interval']}",
            f"Markets above base: {better}/{judged}",
            f"Separate calls: {len(hits)}, hits: {sum(hits)}",
            tabulate(years, headers=["Year", "Calls", "Lift"], floatfmt=".2f"),
            tabulate(
                lengths, headers=["Length", "Bars", "Calls", "Lift"], floatfmt=".2f"
            ),
            f"Hit rate with a group shuffled: {result['hit_rate_with_group_shuffled']}",
            f"Tests: {result['tests']}",
        ]
    )
