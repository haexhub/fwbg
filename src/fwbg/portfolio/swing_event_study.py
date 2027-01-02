"""Registered event-study workflow using the shared swing accounting engine."""

import json
from inspect import getfile
from pathlib import Path

import pandas as pd

from fwbg.optimization.robust_validation import create_walk_forward_folds

from .data import file_fingerprint
from .engine import summarize, summarize_round_trips
from .robustness import _check_series, assess_event_mean_contrast, monthly_returns
from .swing import SwingSettings, run_swing, validate_bars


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
    cases = protocol["cases"]
    if len(cases) != 2 or {case["name"] for case in cases} != {"event", "control"}:
        raise ValueError("event protocol requires one event and one control case")
    if any(case.get("rule") != "close_below_previous_open_close" for case in cases):
        raise ValueError("event cases must use the shared previous-close rule")
    validation = protocol["validation"]
    screen_config = protocol["screen"]
    if (
        any(
            not isinstance(validation[name], int) or validation[name] < 1
            for name in ("permutations", "folds", "initial_months", "family_size")
        )
        or not isinstance(validation["seed"], int)
        or validation["seed"] < 0
        or validation["initial_months"] < 24
        or not 0 < validation["max_p_value"] <= 1
        or screen_config["minimum_round_trips"] < 1
        or screen_config["minimum_mean_return"] < 0
        or screen_config["minimum_half_mean_return"] < 0
        or screen_config["minimum_sharpe"] < 0
        or not 0 < screen_config["maximum_drawdown"] < 1
        or not 0 <= screen_config["minimum_fold_fraction"] <= 1
    ):
        raise ValueError("event validation settings are invalid")
    try:
        split_date = pd.Timestamp(protocol["split_date"])
        start_date = pd.Timestamp(protocol["evaluation_start"])
        end_date = pd.Timestamp(protocol["evaluation_end"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("event study dates are invalid") from error
    if pd.isna(split_date) or not start_date < split_date <= end_date:
        raise ValueError("split date must lie inside the evaluation window")
    markets = protocol["markets"]
    if len(markets) != 1:
        raise ValueError("event protocol requires exactly one registered market")
    market = markets[0]
    symbol = market["symbol"]
    settings_by_case = {}
    for case in cases:
        settings = SwingSettings(
            case["rule"],
            start=protocol["evaluation_start"],
            end=protocol["evaluation_end"],
            capital=protocol["initial_capital"],
            leverage=protocol["leverage"],
            cost_bps=market["cost_bps"],
            cost_multiplier=protocol["cost_multiplier"],
            borrow_rate=0,
            entry_weekdays=tuple(case["entry_weekdays"]),
        )
        settings.validate()
        settings_by_case[case["name"]] = settings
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
        "study_runner": Path(getfile(run_event_open_close_study)),
        "swing_engine": Path(getfile(run_swing)),
        "summarizer": Path(getfile(summarize)),
        "robustness": Path(getfile(assess_event_mean_contrast)),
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
    for case in cases:
        rule = case["name"]
        result = run_swing(bars, settings_by_case[rule])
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
        round_trips = summarize_round_trips(result.round_trips, split_date=split_date)
        metrics = summarize(
            pd.DataFrame(
                {"strategy": result.equity, "cash": protocol["initial_capital"]}
            )
        )["strategy"]
        results[rule] = {
            "metrics": metrics,
            **round_trips,
            "commissions_paid": float(result.ledger.commission.sum()),
            "spread_cost": float(result.ledger.spread_cost.sum()),
        }
    monthly = monthly_returns(pd.DataFrame(curves))
    event_rule, control_rule = "event", "control"
    checks = {
        "event_profit": _check_series(
            monthly[event_rule],
            permutations=validation["permutations"],
            seed=validation["seed"],
        ),
        "event_vs_control": assess_event_mean_contrast(
            pd.read_csv(
                output / event_rule / "round_trips.csv",
                parse_dates=["entry_date", "exit_date"],
            ),
            pd.read_csv(
                output / control_rule / "round_trips.csv",
                parse_dates=["entry_date", "exit_date"],
            ),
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
        begin = fold.test_df.index[0].to_period("M").start_time
        end = fold.test_df.index[-1]
        fold_equity = pd.DataFrame(
            {
                name: pd.concat(
                    [
                        curves[name].loc[curves[name].index < begin].iloc[-1:],
                        curves[name].loc[begin:end],
                    ]
                )
                for name in (event_rule, control_rule)
            }
        )
        fold_equity["cash"] = protocol["initial_capital"]
        fold_metrics = summarize(fold_equity)
        event_return = fold_metrics[event_rule]["total_return"]
        control_return = fold_metrics[control_rule]["total_return"]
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
    raw_p = checks["event_vs_control"]["one_sided_p_value"]
    family_size = validation["family_size"]
    adjusted_p = min(1.0, raw_p * family_size)
    event = results[event_rule]
    control = results[control_rule]
    event_metrics = event["metrics"]
    screen = {
        "minimum_round_trips": (
            event["round_trips"] >= screen_config["minimum_round_trips"]
        ),
        "positive_mean_above_control": bool(
            event["mean_return"] is not None
            and control["mean_return"] is not None
            and event["mean_return"] > screen_config["minimum_mean_return"]
            and event["mean_return"] > control["mean_return"]
        ),
        "positive_means_both_halves": bool(
            event["early_mean_return"] is not None
            and event["late_mean_return"] is not None
            and event["early_mean_return"] > screen_config["minimum_half_mean_return"]
            and event["late_mean_return"] > screen_config["minimum_half_mean_return"]
        ),
        "minimum_sharpe": (
            (event_metrics["sharpe_excess_cash"] or 0)
            >= screen_config["minimum_sharpe"]
        ),
        "maximum_drawdown": (
            abs(event_metrics["max_drawdown"]) <= screen_config["maximum_drawdown"]
        ),
        "minimum_positive_fold_fraction": (
            positive_folds / fold_count >= screen_config["minimum_fold_fraction"]
        ),
        "family_adjusted_event_vs_control_p": adjusted_p <= validation["max_p_value"],
    }
    summary = {
        "status": "historical_research_only",
        "currency": "USD",
        "metrics": results,
        "checks": checks,
        "folds": fold_rows,
        "positive_fold_fraction": positive_folds / fold_count,
        "family_size": family_size,
        "family_adjusted_event_vs_control_p": adjusted_p,
        "screen": screen,
        "screen_passed": all(screen.values()),
        "limitations": protocol["limitations"],
    }
    (output / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    manifest["status"] = "complete"
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Artifacts: {output.resolve()}", flush=True)
    return summary
