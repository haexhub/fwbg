"""Quiet phases: is a large move, its direction or a breakout's follow-through visible?

Descriptive only. Inputs use bars up to the decision close, outcomes start at
the next open. Effects are computed inside each symbol and pooled by pairs.
"""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from tabulate import tabulate

PERIODS = ("discovery", "confirmation")
LARGE_QUANTILE = 0.8
MIN_EFFECT = 0.05
MIN_MARKET_SHARE = 2 / 3
BOOTSTRAP_DRAWS = 10_000
TESTS = 16
# One group: marks the first group, the compared value, the calendar month.
Sample = tuple[NDArray[np.bool_], NDArray[np.float64], NDArray[np.int64]]


@dataclass(frozen=True)
class QuietStudy:
    split: str
    lookback: int = 24
    scale_bars: int = 120
    rank_bars: int = 500
    quiet_rank: float = 0.2
    trend_bars: int = 72
    recent_bars: int = 6

    def __post_init__(self) -> None:
        pd.Timestamp(self.split)


def phase_frame(prices: pd.DataFrame, study: QuietStudy, horizon: int) -> pd.DataFrame:
    """Inputs known at each close plus the outcome over the next *horizon* bars."""
    open_, high, low, close = (prices[c] for c in "OHLC")
    n = study.lookback
    previous = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous).abs(), (low - previous).abs()], axis=1
    ).max(axis=1)
    top, bottom = high.rolling(n).max(), low.rolling(n).min()
    out = pd.DataFrame(index=prices.index)
    # The scale ends before the window, so a quiet window cannot shrink it.
    out["scale"] = true_range.rolling(study.scale_bars).mean().shift(n)
    out["ratio"] = (top - bottom) / out["scale"]
    rank = out["ratio"].rolling(study.rank_bars).rank(pct=True)
    out["known"] = rank.notna()
    out["quiet"] = rank <= study.quiet_rank
    out["duration"] = out["quiet"].groupby((~out["quiet"]).cumsum()).cumsum()
    out["position"] = (close - bottom) / (top - bottom).where(top > bottom)
    out["trend"] = (close.shift(n) - close.shift(n + study.trend_bars)) / out["scale"]
    window_range = true_range.rolling(n).mean()
    out["contraction"] = true_range.rolling(study.recent_bars).mean() / window_range

    above, below = close - top.shift(1), bottom.shift(1) - close
    out["breakout"] = (above > 0).astype(int) - (below > 0).astype(int)
    out["distance"] = np.maximum(above, below) / out["scale"]

    entry = open_.shift(-1)
    out["move"] = (close.shift(-horizon) - entry) / out["scale"]
    up = high.rolling(horizon).max().shift(-horizon) - entry
    down = entry - low.rolling(horizon).min().shift(-horizon)
    out["excursion"] = np.maximum(up, down) / out["scale"]
    out["end"] = pd.Series(prices.index, prices.index).shift(-horizon)
    split = pd.Timestamp(study.split)
    out["period"] = np.select(
        [out["end"] < split, (out.index >= split) & out["end"].notna()], PERIODS, ""
    )
    return out


def spaced(mask: NDArray[np.bool_], gap: int) -> NDArray[np.int64]:
    """Positions of *mask*, each at least *gap* bars after the one before."""
    chosen: list[int] = []
    for i in np.flatnonzero(mask):
        if not chosen or i - chosen[-1] >= gap:
            chosen.append(int(i))
    return np.array(chosen, dtype=np.int64)


def pooled_effect(samples: Sequence[Sample], months: int, factor: float) -> dict:
    """Mean of ``factor * sign(first - second)`` over all pairs inside a symbol.

    With factor 0.5 this is AUC - 0.5; with factor 1 and 0/1 values the
    difference in rates. The interval redraws calendar months for all symbols
    together, because markets move at the same time.
    """
    total, pairs = np.zeros((months, months)), np.zeros((months, months))
    effects = []
    for first, values, month in samples:
        a, b = np.flatnonzero(first), np.flatnonzero(~first)
        if not a.size or not b.size:
            continue
        signs = factor * np.sign(values[a][:, None] - values[b][None, :])
        cells = (month[a][:, None], month[b][None, :])
        np.add.at(total, cells, signs)
        np.add.at(pairs, cells, 1)
        effects.append(signs.mean())
    if not effects:
        return {"effect": None, "low": None, "high": None, "markets": 0, "same_sign": 0}
    effect = total.sum() / pairs.sum()
    rng = np.random.default_rng(0)
    draws = rng.multinomial(months, np.full(months, 1 / months), BOOTSTRAP_DRAWS)
    weight = ((draws @ pairs) * draws).sum(axis=1)
    drawn = ((draws @ total) * draws).sum(axis=1)[weight > 0] / weight[weight > 0]
    tail = 0.05 / TESTS / 2
    low, high = np.quantile(drawn, [tail, 1 - tail])
    return {
        "effect": float(effect),
        "low": float(low),
        "high": float(high),
        "markets": len(effects),
        "same_sign": int(np.sum(np.sign(effects) == np.sign(effect))),
    }


def _symbol_samples(
    prices: pd.DataFrame, study: QuietStudy, horizon: int
) -> dict[tuple[str, str], pd.DataFrame]:
    """Spaced decisions of one symbol per (question, period), with labels and features."""
    data = phase_frame(prices, study, horizon)
    discovery = data["excursion"][data["period"] == "discovery"]
    data["large"] = data["excursion"] >= discovery.quantile(LARGE_QUANTILE)
    data["up"] = data["move"] > 0
    data["tightness"] = -data["ratio"]
    data["trend_size"] = data["trend"].abs()
    data["edge"] = (data["position"] - 0.5).abs()

    side = data["breakout"]
    before = data[["quiet", "known", "tightness", "duration", "contraction"]].shift(1)
    breaks = before.assign(
        quiet=before["quiet"].eq(True),
        known=before["known"].eq(True) & side.ne(0),
        trend=data["trend"].shift(1) * side,
        distance=data["distance"],
        session=((data.index.hour >= 8) & (data.index.hour < 16)).astype(float),
        move=data["move"] * side,
        period=data["period"],
    )
    breaks["carries"] = breaks["move"] > 0

    samples = {}
    for question, table in (("AB", data), ("C", breaks)):
        usable = table["known"].astype(bool) & table["move"].notna()
        for period in PERIODS:
            eligible = usable & (table["period"] == period)
            rows = [
                spaced((eligible & (table["quiet"] == quiet)).to_numpy(), horizon)
                for quiet in (True, False)
            ]
            samples[question, period] = table.iloc[np.sort(np.concatenate(rows))]
    return samples


# question: (sample, label, features inside quiet phases)
QUESTIONS = {
    "A": (
        "AB",
        "large",
        ["tightness", "duration", "trend_size", "contraction", "edge"],
    ),
    "B": ("AB", "up", ["trend", "position"]),
    "C": (
        "C",
        "carries",
        ["tightness", "duration", "contraction", "trend", "distance", "session"],
    ),
}


def analyze_quiet_phases(
    markets: Mapping[str, pd.DataFrame], study: QuietStudy, horizon: int
) -> dict:
    """Group rates and the pooled effect of every predeclared test, by period."""
    by_symbol = {s: _symbol_samples(p, study, horizon) for s, p in markets.items()}
    groups: dict[str, dict] = {}
    tests: dict[str, dict] = {}
    for question, (sample, label, features) in QUESTIONS.items():
        groups[question] = {}
        for period in PERIODS:
            tables = {s: t[sample, period] for s, t in by_symbol.items()}
            groups[question][period] = _group_rates(tables, label)
            for feature in ("quiet", *features):
                effect = _effect(list(tables.values()), label, feature)
                tests.setdefault(f"{question}:{feature}", {})[period] = effect
    for result in tests.values():
        result["passes"] = _passes(result)
    return {
        "analysis": "quiet_phase",
        "notice": "Descriptive: no fills, costs or P&L. Moves in units of the prior mean true range.",
        "study": asdict(study),
        "max_bars_forward": horizon,
        "symbols": sorted(markets),
        "groups": groups,
        "tests": tests,
    }


def _group_rates(tables: Mapping[str, pd.DataFrame], label: str) -> dict:
    rows = pd.concat(tables.values())
    rates = {}
    for name, part in (("quiet", rows[rows["quiet"]]), ("other", rows[~rows["quiet"]])):
        rates[name] = {
            "count": len(part),
            "rate": float(part[label].mean()) if len(part) else None,
            "mean_move": float(part["move"].mean()) if len(part) else None,
        }
    return rates


def _effect(tables: list[pd.DataFrame], label: str, feature: str) -> dict:
    """*quiet* compares label rates of the groups; a feature is ranked inside quiet."""
    if feature == "quiet":
        columns, factor = ("quiet", label), 1.0
    else:
        tables = [t[t["quiet"] & t[feature].notna()] for t in tables]
        columns, factor = (label, feature), 0.5
    months = [t.index.year * 12 + t.index.month for t in tables]
    first = min((m.min() for m in months if len(m)), default=0)
    last = max((m.max() for m in months if len(m)), default=0)
    samples = [
        (
            t[columns[0]].to_numpy(dtype=bool),
            t[columns[1]].to_numpy(dtype=np.float64),
            m.to_numpy() - first,
        )
        for t, m in zip(tables, months)
    ]
    return pooled_effect(samples, int(last - first) + 1, factor)


def _passes(result: Mapping[str, dict]) -> bool:
    found, confirmed = (result[p] for p in PERIODS)
    if found["effect"] is None or confirmed["effect"] is None:
        return False
    return bool(
        min(abs(found["effect"]), abs(confirmed["effect"])) >= MIN_EFFECT
        and found["effect"] * confirmed["effect"] > 0
        and confirmed["low"] * confirmed["high"] > 0
        and confirmed["same_sign"] >= MIN_MARKET_SHARE * confirmed["markets"]
    )


def format_quiet_phases(result: dict) -> str:
    rates = [
        [question, period, group, row["count"], row["rate"], row["mean_move"]]
        for question, periods in result["groups"].items()
        for period, groups in periods.items()
        for group, row in groups.items()
    ]
    effects = [
        [
            name,
            test["discovery"]["effect"],
            *(test["confirmation"][key] for key in ("effect", "low", "high")),
            f"{test['confirmation']['same_sign']}/{test['confirmation']['markets']}",
            "yes" if test["passes"] else "",
        ]
        for name, test in result["tests"].items()
    ]
    return "\n\n".join(
        [
            result["notice"],
            tabulate(
                rates,
                headers=["Question", "Period", "Group", "N", "Rate", "Mean move"],
                floatfmt=".3f",
                missingval="-",
            ),
            tabulate(
                effects,
                headers=["Test", "Disc.", "Conf.", "Low", "High", "Markets", "Pass"],
                floatfmt="+.3f",
                missingval="-",
            ),
        ]
    )
