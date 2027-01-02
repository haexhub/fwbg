"""Registered event-study workflow using the shared swing accounting engine."""

import json
from inspect import getfile
from pathlib import Path

import pandas as pd

from fwbg.optimization.robust_validation import create_walk_forward_folds

from .data import file_fingerprint
from .engine import summarize
from .swing import SwingSettings, run_swing, validate_bars
from .swing_study import _check_series, monthly_returns


def run_event_open_close_study(
    protocol_path: Path, output: Path, protocol: dict
) -> dict:
    """Evaluate a frozen next-session open-to-close event against its control.

    Execution, costs, equity, drawdown and Sharpe all come from the shared swing
    engine and portfolio summarizer. Native FWBG robustness checks operate on
    complete monthly returns; closed-trade returns are emitted by that engine.
    """
    if protocol.get("schema_version") != 1 or protocol.get("base_currency") != "USD":
        raise ValueError("event protocol requires schema 1 and USD")
    if protocol.get("initial_capital") != 10000 or protocol.get("leverage") != 1.0:
        raise ValueError("event protocol requires $10,000 and 1x exposure")
    if protocol.get("rules") != [
        "down_monday_open_close",
        "down_weekday_open_close",
    ]:
        raise ValueError(
            "event protocol must retain the Monday event and Tue-Fri control"
        )
    market = protocol["market"]
    symbol = market["symbol"]
    if symbol != "SPY":
        raise ValueError("the frozen event study is SPY only")
    data_dir = (protocol_path.parent / protocol["data_directory"]).resolve()
    data_manifest = json.loads((data_dir / "manifest.json").read_text())
    if symbol not in data_manifest["markets"]:
        raise ValueError(f"missing declared market {symbol}")
    bars_path = data_dir / symbol / "bars.csv"
    expected_hash = data_manifest["markets"][symbol]["files"]["bars.csv"]["sha256"]
    if file_fingerprint(bars_path)["sha256"] != expected_hash:
        raise ValueError(f"input snapshot changed: {symbol}")
    bars = pd.read_csv(bars_path, index_col=0, parse_dates=True).loc[
        protocol["warmup_start"] : protocol["evaluation_end"]
    ]
    validate_bars(bars)
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    paths = {
        "swing_engine": Path(getfile(run_swing)),
        "summarizer": Path(getfile(summarize)),
        "robustness": Path(getfile(_check_series)),
    }
    manifest = {
        "status": "running",
        "protocol": file_fingerprint(protocol_path),
        "data_manifest": file_fingerprint(data_dir / "manifest.json"),
        "implementations": {
            name: file_fingerprint(path) for name, path in paths.items()
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    results = {}
    curves = {}
    for rule in protocol["rules"]:
        settings = SwingSettings(
            rule,
            start=protocol["evaluation_start"],
            end=protocol["evaluation_end"],
            capital=protocol["initial_capital"],
            leverage=protocol["leverage"],
            cost_bps=market["cost_bps"],
            cost_multiplier=protocol["cost_multiplier"],
            borrow_rate=0,
        )
        result = run_swing(bars, settings)
        if result.bankrupt:
            raise ValueError(f"bankruptcy in {rule}; trial retained as failed")
        folder = output / rule
        folder.mkdir()
        result.equity.to_csv(folder / "equity.csv")
        result.ledger.to_csv(folder / "ledger.csv", index=False)
        result.positions.to_csv(folder / "positions.csv", index=False)
        result.signals.to_csv(folder / "signals.csv", index=False)
        result.round_trips.to_csv(folder / "round_trips.csv", index=False)
        curves[rule] = result.equity
        round_trips = result.round_trips
        cut = pd.Timestamp(protocol["split_date"])
        early = round_trips.loc[round_trips.entry_date < cut, "return"]
        late = round_trips.loc[round_trips.entry_date >= cut, "return"]
        metrics = summarize(
            pd.DataFrame(
                {"strategy": result.equity, "cash": protocol["initial_capital"]}
            )
        )["strategy"]
        results[rule] = {
            "metrics": metrics,
            "round_trips": int(len(round_trips)),
            "mean_trade_return": float(round_trips["return"].mean())
            if len(round_trips)
            else None,
            "early_mean_trade_return": float(early.mean()) if len(early) else None,
            "late_mean_trade_return": float(late.mean()) if len(late) else None,
            "commissions_paid": float(result.ledger.commission.sum()),
            "spread_cost": float(result.ledger.spread_cost.sum()),
        }
    monthly = monthly_returns(pd.DataFrame(curves))
    validation = protocol["validation"]
    event_rule, control_rule = protocol["rules"]
    checks = {
        "event_profit": _check_series(
            monthly[event_rule],
            permutations=validation["permutations"],
            seed=validation["seed"],
        ),
        "event_vs_control": _check_series(
            monthly[event_rule],
            benchmark=monthly[control_rule],
            permutations=validation["permutations"],
            seed=validation["seed"],
        ),
    }
    fold_count = validation["folds"]
    minimum_history = validation["initial_months"]
    test_size = (len(monthly) - minimum_history) // fold_count
    if test_size < 1:
        raise ValueError("insufficient monthly data for the frozen fold protocol")
    folds = create_walk_forward_folds(
        monthly,
        n_folds=fold_count,
        test_size=test_size,
        min_train_size=minimum_history,
        anchored=True,
        embargo_bars=0,
    )
    fold_rows = []
    positive_folds = 0
    for fold in folds:
        event_return = float((1 + fold.test_df[event_rule]).prod() - 1)
        control_return = float((1 + fold.test_df[control_rule]).prod() - 1)
        positive_folds += event_return > 0
        fold_rows.append(
            {
                "fold": fold.fold_id,
                "start": str(fold.test_df.index[0].date()),
                "end": str(fold.test_df.index[-1].date()),
                "event_return": event_return,
                "control_return": control_return,
            }
        )
    pd.DataFrame(fold_rows).to_csv(output / "folds.csv", index=False)
    raw_p = checks["event_vs_control"].get("monte_carlo", {}).get("p_value", 1.0)
    family_size = validation["family_size"]
    adjusted_p = min(1.0, raw_p * family_size)
    summary = {
        "status": "historical_research_only",
        "currency": "USD",
        "metrics": results,
        "checks": checks,
        "folds": fold_rows,
        "positive_fold_fraction": positive_folds / fold_count,
        "family_size": family_size,
        "family_adjusted_event_vs_control_p": adjusted_p,
        "limitations": protocol["limitations"],
    }
    (output / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    manifest["status"] = "complete"
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Artifacts: {output.resolve()}", flush=True)
    return summary
