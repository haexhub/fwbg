"""Long-only selection of the highest-scored names from a changing stock universe.

A period (month or week) is decided on its last session with prices and signals
up to that day, and filled at the next session's close. New names are bought at
equity / ``top_n``; a name that stays selected is not traded again, so small
accounts do not pay a minimum fee for drift. Uninvested cash earns zero.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .engine import validate_daily_index

VOLUME_SESSIONS = 20
VOLUME_MINIMUM = 10
VOLUME_CLASSES = 5
PRICE_COLUMNS = ["date", "symbol", "close_total_return", "close_raw", "dollar_volume"]


@dataclass(frozen=True)
class SelectionSettings:
    """Every value is required: a study states its own universe and costs."""

    rebalance: str
    top_n: int
    min_raw_price: float
    min_dollar_volume: float
    one_way_cost_bps: float
    min_fee: float
    max_volume_share: float
    initial_capital: float
    missing_exit_return: float
    random_draws: int
    seed: int
    max_signal_age_days: int
    max_gap_sessions: int

    def validate(self) -> None:
        """Reject values the simulation cannot honour."""
        if self.rebalance not in ("monthly", "weekly"):
            raise ValueError("rebalance must be monthly or weekly")
        for name in (
            "top_n",
            "max_signal_age_days",
            "max_gap_sessions",
            "random_draws",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        checks = {
            "min_raw_price": self.min_raw_price >= 0,
            "min_dollar_volume": self.min_dollar_volume >= 0,
            "one_way_cost_bps": 0 <= self.one_way_cost_bps < 1000,
            "min_fee": self.min_fee >= 0,
            "max_volume_share": 0 < self.max_volume_share <= 1,
            "initial_capital": self.initial_capital > 0,
            "missing_exit_return": -1 <= self.missing_exit_return <= 0,
        }
        for name, ok in checks.items():
            if not (math.isfinite(getattr(self, name)) and ok):
                raise ValueError(f"{name} is out of range")


@dataclass
class SelectionResult:
    equity: pd.DataFrame
    trades: pd.DataFrame
    holdings: pd.DataFrame
    random_final: np.ndarray
    unrecorded_exits: int


@dataclass
class _Market:
    dates: pd.DatetimeIndex
    symbols: list[str]
    total: np.ndarray
    volume: np.ndarray
    exit_day: dict[int, pd.Timestamp]
    exit_return: dict[int, float]


def _wide(prices: pd.DataFrame, column: str, dates, symbols) -> np.ndarray:
    frame = prices.pivot(index="date", columns="symbol", values=column)
    return frame.reindex(index=dates, columns=symbols).to_numpy(dtype=float)


def _check_prices(prices: pd.DataFrame) -> None:
    if missing := set(PRICE_COLUMNS) - set(prices.columns):
        raise ValueError(f"prices miss columns: {sorted(missing)}")
    if prices.duplicated(["date", "symbol"]).any():
        raise ValueError("prices hold a symbol twice on one day")
    values = prices[["close_total_return", "close_raw", "dollar_volume"]].to_numpy(
        float
    )
    if (
        not np.isfinite(values).all()
        or (values[:, :2] <= 0).any()
        or (values < 0).any()
    ):
        raise ValueError("prices and volumes must be finite, prices positive")


def _check_exits(exits: pd.DataFrame) -> None:
    if exits["symbol"].duplicated().any():
        raise ValueError("exits hold a symbol twice; give a reused ticker its own name")
    returns = exits["final_return"].to_numpy(float)
    if not np.isfinite(returns).all() or (returns < -1).any():
        raise ValueError("exit final_return must be finite and at least -1")


def _decisions(prices, signals, market: _Market, settings) -> dict[int, tuple]:
    """Per execution day: ranked names and every eligible name with its volume class."""
    dates = market.dates
    periods = dates.to_period("M" if settings.rebalance == "monthly" else "W")
    executions = np.flatnonzero(periods[1:] != periods[:-1]) + 1
    raw = _wide(prices, "close_raw", dates, market.symbols)
    column = {symbol: j for j, symbol in enumerate(market.symbols)}
    known = signals[signals["symbol"].isin(column)].sort_values(
        ["known_date", "symbol"], kind="stable"
    )
    median = (
        pd.DataFrame(market.volume)
        .rolling(VOLUME_SESSIONS, min_periods=VOLUME_MINIMUM)
        .median()
        .to_numpy()
    )
    decisions = {}
    for execution in executions:
        day = execution - 1
        date = dates[day]
        recent = known[
            (known["known_date"] < date)
            & (
                known["known_date"]
                >= date - pd.Timedelta(days=settings.max_signal_age_days)
            )
        ].drop_duplicates("symbol", keep="last")
        eligible = []
        for symbol, score in zip(recent["symbol"], recent["score"]):
            j = column[symbol]
            if (
                np.isfinite(raw[day, j])
                and raw[day, j] >= settings.min_raw_price
                and np.isfinite(median[day, j])
                and median[day, j] >= settings.min_dollar_volume
            ):
                eligible.append((-float(score), symbol, j, float(median[day, j])))
        eligible.sort()
        order = sorted(eligible, key=lambda item: item[3])
        classes = {
            item[2]: rank * VOLUME_CLASSES // len(order)
            for rank, item in enumerate(order)
        }
        limits = {
            j: median[day, j] * settings.max_volume_share for j in column.values()
        }
        decisions[int(execution)] = (
            [item[2] for item in eligible[: settings.top_n]],
            classes,
            limits,
        )
    return decisions


def _scaled_buys(
    wanted: np.ndarray, cash: float, rate: float, min_fee: float
) -> np.ndarray:
    """Largest common share of the wanted notionals that cash pays including fees."""

    def total(share: float) -> float:
        notional = share * wanted
        return float((notional + np.maximum(min_fee, notional * rate)).sum())

    if total(1.0) <= cash:
        return wanted
    low, high = 0.0, 1.0
    for _ in range(55):
        middle = (low + high) / 2
        low, high = (middle, high) if total(middle) <= cash else (low, middle)
    return low * wanted


def _mark(market: _Market, held: dict[int, list], i: int, settings) -> list[tuple]:
    """Mark positions to day *i*; remove vanished names as (column, proceeds, recorded)."""
    gone = []
    for j in list(held):
        position, price = held[j], market.total[i, j]
        if np.isfinite(price):
            position[0] *= price / position[1]
            position[1], position[2] = price, 0
            continue
        position[2] += 1
        # an entry older than the last price belongs to an earlier listing
        last_priced = market.dates[i - position[2]]
        recorded = (
            j in market.exit_day and last_priced <= market.exit_day[j] < market.dates[i]
        )
        if recorded or position[2] >= settings.max_gap_sessions:
            change = market.exit_return[j] if recorded else settings.missing_exit_return
            gone.append((j, position[0] * (1 + change), recorded))
            del held[j]
    return gone


def _simulate(
    market: _Market,
    decisions: dict[int, tuple],
    choose: Callable[[int, list[int], dict[int, int]], list[int]],
    settings: SelectionSettings,
    *,
    record: bool = False,
):
    rate, first = settings.one_way_cost_bps / 10_000, min(decisions)
    cash = settings.initial_capital
    held: dict[
        int, list
    ] = {}  # column -> [value, last total-return price, missing days]
    equity, trades, holdings = [cash], [], []
    unrecorded = 0
    limits: dict[int, float] = {}
    leaving: dict[int, int] = {}  # deselected column -> day of its rebalance

    def fill_limit(i, j):
        """The order limit known at the decision, capped by the volume of the fill day."""
        limit = min(limits[j], market.volume[i, j] * settings.max_volume_share)
        return limit if np.isfinite(limit) and np.isfinite(market.total[i, j]) else 0.0

    def note(i, j, notional, cost, rebalance=None):
        if record:
            trades.append(
                (
                    market.dates[(i if rebalance is None else rebalance) - 1],
                    market.dates[i],
                    market.symbols[j],
                    notional,
                    cost,
                )
            )

    for i in range(first, len(market.dates)):
        for j, proceeds, recorded in _mark(market, held, i, settings):
            unrecorded += not recorded
            cash += proceeds
            note(i, j, -proceeds, 0.0)
        if i in decisions:
            ranked, classes, limits = decisions[i]
            target = choose(i, ranked, classes)
            leaving = {j: i for j in held if j not in target}
        # what cannot be sold today, in full or in part, stays for the next close
        for j, rebalance in list(leaving.items()):
            if j not in held:
                del leaving[j]
                continue
            notional = min(held[j][0], fill_limit(i, j))
            fee = max(settings.min_fee, notional * rate)
            if notional <= fee:
                continue  # nothing worth selling today: try the next close
            cash += notional - fee
            held[j][0] -= notional
            note(i, j, -notional, fee, rebalance)
            if held[j][0] <= 1e-9:
                del held[j], leaving[j]
        if i in decisions:
            size = (cash + sum(p[0] for p in held.values())) / settings.top_n
            names = [
                j for j in target if j not in held and np.isfinite(market.total[i, j])
            ]
            wanted = np.array([min(size, fill_limit(i, j)) for j in names], dtype=float)
            if len(names):
                for j, notional in zip(
                    names, _scaled_buys(wanted, cash, rate, settings.min_fee)
                ):
                    fee = max(settings.min_fee, notional * rate)
                    if notional <= fee:
                        continue
                    cash -= notional + fee
                    held[j] = [float(notional), market.total[i, j], 0]
                    note(i, j, float(notional), float(fee))
        total = cash + sum(p[0] for p in held.values())
        equity.append(total)
        if record:
            holdings.extend(
                (market.dates[i], market.symbols[j], p[0] / total)
                for j, p in held.items()
            )
    return np.array(equity), trades, holdings, unrecorded


def _shadow(settings: SelectionSettings, draw: int, total: np.ndarray):
    """A random pick that changes when the real selection changes or it loses its price.

    Dropping out of the signals or filters alone does not force a trade; the real
    selection has no such extra turnover either.

    The volume class is matched when a name is picked, not again while it is kept.
    A class without another free name is replaced by any other one.
    """
    rng = np.random.default_rng([settings.seed, draw])
    shadows: dict[int, int] = {}

    def choose(i, ranked, classes):
        released = set()
        for name in list(shadows):
            if name not in ranked or not np.isfinite(total[i - 1, shadows[name]]):
                released.add(shadows.pop(name))
        for name in ranked:
            if name in shadows:
                continue
            taken = set(shadows.values())
            free = [j for j in classes if j not in taken]
            # redrawing a released name would skip the trade the real selection paid for
            fresh = [j for j in free if j not in released]
            pool = [j for j in fresh if classes[j] == classes[name]] or fresh or free
            if pool:
                shadows[name] = int(rng.choice(sorted(pool)))
        return [shadows[name] for name in ranked if name in shadows]

    return choose


def _universe(market: _Market, decisions: dict[int, tuple], settings) -> np.ndarray:
    """All eligible names, equal weight, proportional cost only: a yardstick."""
    rate = settings.one_way_cost_bps / 10_000
    cash, held, equity = settings.initial_capital, {}, [settings.initial_capital]
    for i in range(min(decisions), len(market.dates)):
        cash += sum(proceeds for _, proceeds, _ in _mark(market, held, i, settings))
        total = cash + sum(p[0] for p in held.values())
        if i in decisions:
            names = [j for j in decisions[i][1] if np.isfinite(market.total[i, j])]
            # names without a price today cannot be traded and keep their value
            stuck = {
                j: p for j, p in held.items() if not np.isfinite(market.total[i, j])
            }
            free = total - sum(p[0] for p in stuck.values())
            size = free / len(names) if names else 0.0
            turnover = sum(
                abs((size if j in names else 0.0) - (held[j][0] if j in held else 0.0))
                for j in (set(names) | set(held)) - set(stuck)
            )
            size *= 1 - rate * turnover / free if free > 0 else 1.0
            held = stuck | {j: [size, market.total[i, j], 0] for j in names}
            cash = 0.0 if names else free - rate * turnover
            total = cash + sum(p[0] for p in held.values())
        equity.append(total)
    return np.array(equity)


def _buy_and_hold(benchmark: np.ndarray, settings: SelectionSettings) -> np.ndarray:
    """The benchmark bought once with the costs and sizing of a selection order."""
    capital, rate = settings.initial_capital, settings.one_way_cost_bps / 10_000
    invested = float(
        _scaled_buys(np.array([capital]), capital, rate, settings.min_fee)[0]
    )
    fee = max(settings.min_fee, invested * rate)
    if invested <= fee:
        invested = fee = 0.0
    return capital - invested - fee + invested * benchmark / benchmark[0]


def prepare_selection(
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    exits: pd.DataFrame,
    benchmark: pd.Series,
    settings: SelectionSettings,
    start: pd.Timestamp | None = None,
) -> tuple[_Market, dict[int, tuple], int]:
    """Check every input and return the market, its decisions and the first fill day.

    Simulates nothing, so a holdout look can be checked before it is counted.
    With ``start`` the account opens at the first rebalance on or after it, in
    cash if nothing is eligible then: a gap in the signals must not shorten the
    window. Signals that never make anything eligible there are refused, since
    such a look would show nothing. Without ``start``, the account opens with
    the first eligible signal.
    """
    settings.validate()
    validate_daily_index(benchmark.index, "benchmark")
    _check_prices(prices)
    _check_exits(exits)
    if not np.isfinite(signals["score"].to_numpy(float)).all():
        raise ValueError("scores must be finite")
    if not np.isfinite(benchmark.to_numpy(float)).all() or (benchmark <= 0).any():
        raise ValueError("benchmark prices must be positive and finite")
    dates, symbols = benchmark.index, sorted(prices["symbol"].unique())
    if not set(prices["date"]) <= set(dates):
        raise ValueError(
            "prices hold days that are missing from the benchmark calendar"
        )
    if prices["date"].max() < dates[-1]:
        raise ValueError(
            "the benchmark runs past the last price; every holding would seem to vanish"
        )
    column = {symbol: j for j, symbol in enumerate(symbols)}
    known_exits = exits[exits["symbol"].isin(column)]
    market = _Market(
        dates=dates,
        symbols=symbols,
        total=_wide(prices, "close_total_return", dates, symbols),
        volume=_wide(prices, "dollar_volume", dates, symbols),
        exit_day={
            column[s]: d
            for s, d in zip(known_exits["symbol"], known_exits["last_date"])
        },
        exit_return={
            column[s]: float(r)
            for s, r in zip(known_exits["symbol"], known_exits["final_return"])
        },
    )
    decisions = _decisions(prices, signals, market, settings)
    if start is not None:
        decisions = {i: d for i, d in decisions.items() if dates[i] >= start}
    traded = [i for i, d in decisions.items() if d[0]]
    if not traded:
        raise ValueError("no eligible signal in any completed period")
    first = min(traded if start is None else decisions)
    return market, {i: d for i, d in decisions.items() if i >= first}, first


def run_selection(
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    exits: pd.DataFrame,
    benchmark: pd.Series,
    settings: SelectionSettings,
    *,
    start: pd.Timestamp | None = None,
) -> SelectionResult:
    """Trade the selection and its comparators on the benchmark's calendar.

    ``signals`` holds known_date, symbol, score; ``exits`` holds symbol,
    last_date, final_return relative to the last close. A held name without a
    price leaves by its exit entry, else after ``max_gap_sessions`` sessions at
    ``missing_exit_return``; neither rule looks at later prices.

    With ``start``, a new account opens at the first rebalance on or after that
    day, decided on the session before; earlier rows are history only.
    """
    market, decisions, first = prepare_selection(
        prices, signals, exits, benchmark, settings, start
    )
    equity, trades, holdings, unrecorded = _simulate(
        market, decisions, lambda _i, ranked, _classes: ranked, settings, record=True
    )
    random_final = np.array(
        [
            _simulate(
                market, decisions, _shadow(settings, draw, market.total), settings
            )[0][-1]
            for draw in range(settings.random_draws)
        ]
    )
    index = market.dates[first - 1 :]
    frame = pd.DataFrame(
        {
            "selection": equity,
            "universe": _universe(market, decisions, settings),
            "benchmark": np.concatenate(
                [
                    [settings.initial_capital],
                    _buy_and_hold(benchmark.to_numpy(float)[first:], settings),
                ]
            ),
            "cash": settings.initial_capital,
        },
        index=index,
    ).rename_axis("date")
    return SelectionResult(
        frame,
        pd.DataFrame(
            trades,
            columns=["decision_date", "execution_date", "symbol", "notional", "cost"],
        ),
        pd.DataFrame(holdings, columns=["date", "symbol", "weight"]),
        random_final,
        unrecorded,
    )
