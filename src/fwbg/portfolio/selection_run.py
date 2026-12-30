"""Config, long-format CSV inputs and artifacts for ``portfolio.cli select``."""

from __future__ import annotations

import json
import math
import os
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import file_fingerprint
from .engine import summarize
from .robustness import _check_series, monthly_returns
from .selection import (
    PRICE_COLUMNS,
    SelectionSettings,
    prepare_selection,
    run_selection,
)

INPUTS = ("prices", "signals", "exits", "benchmark")


def load_selection_config(path: Path) -> tuple[dict, SelectionSettings]:
    """Read and validate a config; every setting and input file is required."""
    config = json.loads(path.read_text())
    names = {f.name for f in fields(SelectionSettings)}
    required = names | {"schema_version", "name", "base_currency", *INPUTS}
    if extra := set(config) - required:
        raise ValueError(f"unknown selection config fields: {sorted(extra)}")
    if missing := required - set(config):
        raise ValueError(f"missing selection config fields: {sorted(missing)}")
    if config["schema_version"] != 1:
        raise ValueError("schema_version=1 is required")
    settings = SelectionSettings(**{name: config[name] for name in names})
    settings.validate()
    return config, settings


def _read_long(path: Path, date: str, columns: list[str], end_date: str | None):
    # "NA" is a ticker, not a missing value
    header = pd.read_csv(path, nrows=0).columns
    empty = {name: [""] for name in header if name != "symbol"}
    frame = pd.read_csv(
        path, keep_default_na=False, na_values=empty, dtype={"symbol": str}
    )
    if missing := set(columns) - set(frame.columns):
        raise ValueError(f"{path.name} misses columns: {sorted(missing)}")
    frame[date] = pd.to_datetime(frame[date], format="%Y-%m-%d")
    if frame[date].isna().any():
        row = int(frame[date].isna().to_numpy().argmax()) + 2
        raise ValueError(f"{path.name} line {row}: {date} is empty")
    if end_date is not None:
        frame = frame[frame[date] < pd.Timestamp(end_date)]
    return frame


def _load_inputs(config_path: Path, config: dict, end_date: str | None) -> tuple:
    """Prices, signals, exits and benchmark, without rows from ``end_date`` on."""
    paths = {name: config_path.parent / config[name] for name in INPUTS}
    prices = _read_long(paths["prices"], "date", PRICE_COLUMNS, end_date)
    signals = _read_long(
        paths["signals"], "known_date", ["known_date", "symbol", "score"], end_date
    )
    exits = _read_long(
        paths["exits"], "last_date", ["symbol", "last_date", "final_return"], end_date
    )
    benchmark = (
        _read_long(paths["benchmark"], "date", ["date", "close_total_return"], end_date)
        .set_index("date")["close_total_return"]
        .astype(float)
    )
    return prices, signals, exits, benchmark


def check_holdout_inputs(config_path: Path, output: Path, cutoff: str) -> str:
    """Refuse a holdout look that could not finish; return its exclusive end date.

    A look is counted before it runs, so whatever can be refused must be refused
    here. Nothing is simulated, and an error names only a fault of the inputs.
    """
    config, settings = load_selection_config(config_path)
    prices, signals, exits, benchmark = _load_inputs(config_path, config, None)
    dates = benchmark.index
    _, _, first = prepare_selection(
        prices, signals, exits, benchmark, settings, pd.Timestamp(cutoff)
    )
    if len(dates) - first < 2:
        raise ValueError("the holdout needs two sessions from its first rebalance on")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not os.access(output.parent, os.W_OK):
        raise ValueError(f"cannot write to {output.parent}")
    return str((dates[-1] + pd.Timedelta(days=1)).date())


def run_selection_experiment(
    config_path: Path,
    output: Path,
    end_date: str | None = None,
    holdout_start: str | None = None,
) -> dict:
    """Run a selection and write its artifacts to a new directory.

    ``end_date`` (YYYY-MM-DD, exclusive) drops later rows of every input before
    anything is computed; the research gate passes the card's cutoff here.
    ``holdout_start`` (YYYY-MM-DD, inclusive) is the first day that may trade: a
    holdout look opens a new account there and uses earlier rows as history only.
    """
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    config, settings = load_selection_config(config_path)
    paths = {name: config_path.parent / config[name] for name in INPUTS}
    prices, signals, exits, benchmark = _load_inputs(config_path, config, end_date)
    start = None if holdout_start is None else pd.Timestamp(holdout_start)
    result = run_selection(prices, signals, exits, benchmark, settings, start=start)

    metrics = summarize(result.equity)
    monthly = None
    against_benchmark = {
        "status": "total_loss",
        "checks_passed": False,
        "reason": "A series lost all its capital; monthly returns are undefined",
    }
    if (result.equity > 0).all(axis=None):
        monthly = monthly_returns(result.equity)
        against_benchmark = _check_series(
            monthly["selection"],
            benchmark=monthly["benchmark"],
            permutations=10_000,
            seed=settings.seed,
        )
    years = metrics["selection"]["years"]
    random_cagr = (result.random_final / settings.initial_capital) ** (1 / years) - 1
    reached = int((random_cagr >= metrics["selection"]["cagr"]).sum())
    random = {
        "draws": len(random_cagr),
        "median_cagr": float(np.median(random_cagr)),
        "p_value": (reached + 1) / (len(random_cagr) + 1),
    }
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "data_end_exclusive": end_date,
        "holdout_start": holdout_start,
        "metrics": metrics,
        "random": random,
        "against_benchmark": against_benchmark,
        "trades": len(result.trades),
        "trade_costs": float(result.trades["cost"].sum()),
        "unrecorded_exits": result.unrecorded_exits,
        "provenance": {
            "config": file_fingerprint(config_path),
            **{name: file_fingerprint(path) for name, path in paths.items()},
        },
        "status": "historical_research_only",
    }
    output.mkdir(parents=True, exist_ok=False)
    result.equity.to_csv(output / "equity.csv")
    result.trades.to_csv(output / "trades.csv", index=False)
    result.holdings.to_csv(output / "holdings.csv", index=False)
    if monthly is not None:
        monthly.to_csv(output / "monthly_returns.csv")
    pd.Series(random_cagr, name="cagr").to_csv(output / "random_draws.csv", index=False)
    (output / "results.json").write_text(
        json.dumps(report, indent=2, default=_plain, allow_nan=False) + "\n"
    )
    (output / "report.md").write_text(_report(config, result, metrics, random))
    print(_report(config, result, metrics, random))
    print(f"Artifacts: {output.resolve()}")
    return report


def _plain(value):
    if isinstance(value, np.generic):
        item = value.item()
        return None if isinstance(item, float) and not math.isfinite(item) else item
    raise TypeError(f"not serialisable: {type(value).__name__}")


def _report(config, result, metrics, random) -> str:
    lines = [
        f"# {config['name']}",
        "",
        f"{config['base_currency']}, {result.equity.index[0].date()} to "
        f"{result.equity.index[-1].date()}, {len(result.trades)} trades, "
        f"{result.trades['cost'].sum():.0f} costs. Net of assumed costs, before tax.",
        "",
        "| Series | CAGR | Max drawdown | Sharpe over cash |",
        "|---|---|---|---|",
    ]
    for name in ("selection", "benchmark", "universe", "cash"):
        row = metrics[name]
        sharpe = row["sharpe_excess_cash"]
        lines.append(
            f"| {name} | {row['cagr']:.2%} | {row['max_drawdown']:.2%} | "
            f"{'-' if sharpe is None else format(sharpe, '.2f')} |"
        )
    lines += [
        "",
        f"Random picks ({random['draws']} draws, same size, volume class and turnover): "
        f"median CAGR {random['median_cagr']:.2%}, p = {random['p_value']:.3f}. "
        "A pick comes from another class only if its own has no other free name.",
        "",
        f"Names that vanished without an exit entry: {result.unrecorded_exits}.",
        "The universe series pays proportional costs only; it is a yardstick, not a tradable book.",
        "",
    ]
    return "\n".join(lines)
