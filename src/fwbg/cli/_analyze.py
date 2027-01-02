"""CLI handler for `fwbg analyze` — MFE/MAE exit analysis."""

import argparse
import os
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path

from fwbg_sdk.enums import Timeframe

from fwbg.cli._analyze_phases import (
    PhaseStudy,
    _file_symbol,
    _file_timeframe,
    _phase_file_problem,
    _study_name,
    _write_quiet_report,
)
from fwbg.cli._analyze_signal_events import (
    add_signal_event_arguments,
    signal_event_config,
    validate_signal_event_args,
    write_signal_event_report,
)
from fwbg.core.config import StrategyConfig
from fwbg.data import config as data_config
from fwbg.exploration.channel import ChannelStudy
from fwbg.exploration.events import EventStudy
from fwbg.exploration.exit_analyzer import (
    analyze_asset,
    format_terminal_output,
    write_json,
)
from fwbg.exploration.phase_filter import PhaseFilterStudy
from fwbg.exploration.quiet import QuietStudy
from fwbg.exploration.swing_range import SwingRangeStudy
from fwbg.exploration.triangle import TriangleStudy
from fwbg.research.analysis import analysis_config, record_analysis
from fwbg.research.runs import GATE_ENV, GateDenied, gate_enabled
from fwbg.cli._analyze_gate import check_analysis


def run_analyze(argv):
    parser = argparse.ArgumentParser(
        description="Measure range breakout events or analyze TP/SL ranges via MFE/MAE",
        epilog="""
Every analysis needs --research-id and --note, reads only data before the
card's holdout cutoff and is recorded in the research register.

Examples:
  fwbg analyze BRENT_HOUR.csv --research-id S-0001 --note "TP/SL ranges"
  fwbg analyze BRENT_HOUR.csv --strategy-file strategies/configs/exploration_scalping.json \
      --research-id S-0001 --note "ranges for the scalping exits"
  fwbg analyze --asset-class COMMODITY --max-bars 96 --research-id S-0001 --note "..."
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "asset",
        nargs="*",
        help="Asset file (e.g. BRENT_HOUR.csv); several only for a quiet-phase study",
    )
    parser.add_argument(
        "--asset-class",
        help="Analyze all assets of a class (FOREX, INDEX, COMMODITY, CRYPTO)",
    )
    parser.add_argument(
        "--strategy-file", help="Strategy JSON: exit strategy, datasource and timeframe"
    )
    parser.add_argument(
        "--data-path",
        metavar="DIR",
        help="Data directory (overrides the strategy's datasource)",
    )
    parser.add_argument(
        "--max-bars", type=int, default=48, help="Forward window in bars (default: 48)"
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (default: {workspace}/test_results/exploration)",
    )
    add_signal_event_arguments(parser)
    event = parser.add_argument_group("range breakout event study")
    event.add_argument(
        "--event-lookback", type=int, help="Prior bars forming the range"
    )
    event.add_argument(
        "--near-atr", type=float, help="Near-miss band in ATR (default 0.1)"
    )
    event.add_argument(
        "--stop-atr", type=float, help="Observe stops at this ATR distance"
    )
    event.add_argument(
        "--target-atr", type=float, help="Target ATR distance for stop analysis"
    )
    event.add_argument(
        "--reentry-after-stop",
        action="store_true",
        help="Also simulate one re-entry after a later close recovers the original fill",
    )
    quiet = parser.add_argument_group("quiet-phase study")
    quiet.add_argument(
        "--quiet-split",
        metavar="YYYY-MM-DD",
        help="Study sideways phases of all assets together; confirmation starts here",
    )
    quiet.add_argument(
        "--quiet-extend",
        type=float,
        metavar="FACTOR",
        help="Grow each phase to the left within this multiple of its range",
    )
    quiet.add_argument(
        "--quiet-rank",
        type=float,
        help="Share of the narrowest recent windows that count as quiet (default: 0.2)",
    )
    quiet.add_argument(
        "--quiet-tests",
        type=int,
        help="Tests in the whole family, earlier studies included "
        "(default: 21 with --channel, else 16)",
    )
    quiet.add_argument(
        "--swing-range",
        action="store_true",
        help="Study wide ranges with completed and failed breaks instead of quiet phases",
    )
    quiet.add_argument(
        "--phase-filter",
        action="store_true",
        help="Train a walk-forward filter for phases before large moves instead",
    )
    quiet.add_argument(
        "--triangle",
        action="store_true",
        help="Study breaks of converging triangles instead of quiet phases",
    )
    quiet.add_argument(
        "--channel",
        action="store_true",
        help="Study breaks of parallel channels instead of quiet phases",
    )
    quiet.add_argument(
        "--resample", metavar="TIMEFRAME", help="Build bars of this timeframe first"
    )
    group = parser.add_argument_group("research register")
    group.add_argument(
        "--research-id", metavar="S-NNNN", help="research card the analysis serves"
    )
    group.add_argument("--note", help="one line: what the analysis is for")
    group.add_argument("--reason", help="why an identical analysis runs again")
    group.add_argument(
        "--check",
        action="store_true",
        help="check the analysis against the register without reading study data or recording a trial",
    )
    args = parser.parse_args(argv)

    signal_event_mode = validate_signal_event_args(args, parser)

    study = None
    if args.event_lookback is not None:
        if args.max_bars < 1:
            parser.error("--max-bars must be positive")
        try:
            study = EventStudy(
                args.event_lookback,
                0.1 if args.near_atr is None else args.near_atr,
                args.stop_atr,
                args.target_atr,
                args.reentry_after_stop,
            )
        except ValueError as exc:
            parser.error(str(exc))
    elif args.reentry_after_stop or any(
        x is not None for x in (args.near_atr, args.stop_atr, args.target_atr)
    ):
        parser.error("event options require --event-lookback")

    quiet_study: PhaseStudy | None = None
    if args.quiet_split is not None:
        if study is not None:
            parser.error("--quiet-split and --event-lookback are separate studies")
        if args.max_bars < 1:
            parser.error("--max-bars must be positive")
        try:
            if date.fromisoformat(args.quiet_split).isoformat() != args.quiet_split:
                raise ValueError("--quiet-split takes a date as YYYY-MM-DD")
            tests = args.quiet_tests
            if tests is None:
                # Seven questions on each of three timeframes, else 16.
                tests = 21 if args.channel else 16
            family = {"tests": tests}
            rank = {} if args.quiet_rank is None else {"quiet_rank": args.quiet_rank}
            others = [
                args.swing_range,
                args.phase_filter,
                args.triangle,
                args.channel,
            ]
            if any(others) and (rank or args.quiet_extend is not None):
                raise ValueError(
                    "--quiet-rank and --quiet-extend apply to quiet phases only"
                )
            if rank and not 0 < args.quiet_rank <= 1:
                raise ValueError("--quiet-rank is a share above 0 and at most 1")
            if sum(others) > 1:
                raise ValueError(
                    "--swing-range, --phase-filter, --triangle and --channel are "
                    "separate studies"
                )
            if args.phase_filter:
                quiet_study = PhaseFilterStudy(args.quiet_split, **family)
            elif args.swing_range:
                quiet_study = SwingRangeStudy(args.quiet_split, **family)
            elif args.triangle:
                quiet_study = TriangleStudy(args.quiet_split, **family)
            elif args.channel:
                quiet_study = ChannelStudy(args.quiet_split, **family)
            else:
                quiet_study = QuietStudy(
                    args.quiet_split, extend=args.quiet_extend, **rank, **family
                )
            if args.resample:
                args.resample = Timeframe.from_str(args.resample).canonical
        except ValueError as exc:
            parser.error(str(exc))
    elif (
        args.resample
        or args.swing_range
        or args.phase_filter
        or args.triangle
        or args.channel
        or args.quiet_extend is not None
        or args.quiet_rank is not None
        or args.quiet_tests is not None
    ):
        parser.error("the options of the quiet-phase study require --quiet-split")
    elif len(args.asset) > 1:
        parser.error("several assets require --quiet-split")

    if args.output_dir is None:
        from fwbg.results.storage import RESULTS_BASE_PATH

        args.output_dir = os.path.join(RESULTS_BASE_PATH, "exploration")

    if not args.asset and not args.asset_class:
        parser.error("Either asset file or --asset-class required")

    exit_strategy = "atr_based"
    exit_params = {"atr_period": 14}
    strategy = StrategyConfig()
    timeframe = data_config.TIMEFRAME
    if args.strategy_file:
        try:
            strategy = StrategyConfig.from_json_file(args.strategy_file)
            if strategy.timeframe:
                timeframe = Timeframe.from_str(strategy.timeframe).canonical
        except (OSError, ValueError) as exc:
            parser.error(f"--strategy-file {args.strategy_file}: {exc}")
        exit_strategy, exit_params = _exit_strategy(
            strategy, exit_strategy, exit_params
        )

    data_config.use_data_path(strategy.datasource, args.data_path)
    files = [
        path
        for asset in args.asset or [None]
        for path in _resolve_files(asset, args.asset_class, timeframe)
    ]
    if quiet_study is not None:
        problem = _phase_file_problem(files, args.resample)
        if problem:
            parser.error(problem)
    window = {"start_date": strategy.start_date, "end_date": strategy.end_date}
    if args.check and not gate_enabled():
        parser.error(f"--check needs the research gate ({GATE_ENV} is off)")
    if signal_event_mode:
        signal_path = os.path.abspath(args.signal_file)
        config = signal_event_config(args, files[0], strategy, timeframe, window)

        def produce_signal_events(output: Path, allowed: dict[str, str | None]) -> None:
            write_signal_event_report(files[0], signal_path, output, args, allowed)

        if gate_enabled():
            if args.check:
                check_analysis(args, config, files)
            _record_analysis(
                args,
                config,
                files,
                event_reports=(Path(args.output_dir), produce_signal_events),
            )
        else:
            print(
                f"Warning: {GATE_ENV}=off - this analysis is neither gated nor recorded",
                file=sys.stderr,
            )
            os.makedirs(args.output_dir, exist_ok=True)
            write_signal_event_report(
                files[0], signal_path, Path(args.output_dir), args, window
            )
        return

    if gate_enabled():
        if not args.research_id:
            parser.error(
                "--research-id S-NNNN is required: the register must know which data "
                "shaped a strategy"
            )
        config = analysis_config(
            exit_strategy,
            exit_params,
            args.max_bars,
            _file_timeframe(files[0], timeframe),
            datasource=strategy.datasource,
            data_path=os.path.abspath(args.data_path) if args.data_path else None,
            **window,
        )
        if quiet_study is not None:
            config.pop("exit_strategies")
            config.update(analysis=_study_name(quiet_study), study=asdict(quiet_study))
            config["timeframe"] = args.resample or config["timeframe"]

            def produce_quiet(output: Path, allowed: dict[str, str | None]) -> None:
                _write_quiet_report(files, output, quiet_study, args, allowed)

            if args.check:
                check_analysis(args, config, files)
            _record_analysis(
                args,
                config,
                files,
                event_reports=(Path(args.output_dir), produce_quiet),
            )
            return
        if study is not None:
            config.pop("exit_strategies")
            config.update(analysis="range_breakout", event=asdict(study), atr_period=14)

            def produce(output: Path, allowed: dict[str, str | None]) -> None:
                _write_reports(
                    files,
                    output,
                    exit_strategy,
                    exit_params,
                    args.max_bars,
                    allowed,
                    study,
                )

            if args.check:
                check_analysis(args, config, files)
            _record_analysis(
                args, config, files, event_reports=(Path(args.output_dir), produce)
            )
            return
        if args.check:
            check_analysis(args, config, files)
        _, window = _record_analysis(args, config, files)
    else:
        print(
            f"Warning: {GATE_ENV}=off - this analysis is neither gated nor recorded",
            file=sys.stderr,
        )
    os.makedirs(args.output_dir, exist_ok=True)
    if quiet_study is not None:
        _write_quiet_report(files, Path(args.output_dir), quiet_study, args, window)
        return

    _write_reports(
        files,
        Path(args.output_dir),
        exit_strategy,
        exit_params,
        args.max_bars,
        window,
        study,
    )


def _write_reports(
    files: list[str],
    output: Path,
    exit_strategy: str,
    exit_params: dict,
    max_bars: int,
    window: dict[str, str | None],
    study: EventStudy | None,
) -> None:
    for data_file in files:
        symbol = os.path.basename(data_file).replace(".csv", "")
        print(f"\n{'=' * 60}")
        print(f"  Analyzing {symbol}")
        print(f"{'=' * 60}")

        result = analyze_asset(
            data_file,
            exit_strategy,
            exit_params,
            max_bars,
            window["start_date"],
            window["end_date"],
            event_study=study,
        )
        print(format_terminal_output(result))

        suffix = ".events.json" if study else ".json"
        out_path = os.path.join(output, symbol + suffix)
        write_json(result, out_path)
        print(f"\n  -> {out_path}")


def _record_analysis(args, config, files, *, event_reports=None):
    """Put the analysis on record before it reads data; return the trial and its window.

    Exits with 2 if the register refuses it (see :func:`record_analysis`).
    """
    try:
        trial, window = record_analysis(
            args.research_id,
            config,
            [_file_symbol(path) for path in files],
            args.note,
            reason=args.reason,
            event_reports=event_reports,
        )
    except GateDenied as exc:
        print("Research gate refused the analysis:", file=sys.stderr)
        for denial in exc.denials:
            print(f"  - [{denial.code.value}] {denial.message}", file=sys.stderr)
        raise SystemExit(2) from None
    print(
        f"Research: recorded as {trial.trial_id} of {trial.strategy}; "
        f"data before {window['end_date']} (end exclusive)"
    )
    return trial, window


def _exit_strategy(strategy, default_name, default_params):
    """Name and params of the strategy's first exit strategy, else the defaults."""
    if not strategy.exit_strategies:
        return default_name, default_params
    first = strategy.exit_strategies[0]
    if len(strategy.exit_strategies) > 1:
        print(
            f"Note: the strategy has {len(strategy.exit_strategies)} exit strategies; "
            f"analyzing with the first ({first.name})",
            file=sys.stderr,
        )
    return first.name, dict(first.params)


def _resolve_files(asset, asset_class, timeframe):
    """Resolve data file paths from asset name or asset class."""
    if asset:
        # Try direct/absolute path first (no DATA_PATH needed)
        if os.path.isabs(asset) and os.path.exists(asset):
            return [asset]
        if os.path.exists(asset):
            return [asset]
        # Try under DATA_PATH
        if data_config.DATA_PATH:
            path = os.path.join(data_config.DATA_PATH, asset)
            if os.path.exists(path):
                return [path]
        raise FileNotFoundError(f"Data file not found: {asset}")

    if not data_config.DATA_PATH:
        raise FileNotFoundError(
            "DATA_PATH not configured — set 'datasource' in strategy or use --data-path"
        )

    from fwbg.data.assets import AssetRegistry

    registry = AssetRegistry()
    symbols = registry.symbols_by_class(asset_class.upper())
    files = []
    for sym in symbols:
        path = os.path.join(data_config.DATA_PATH, f"{sym}_{timeframe}.csv")
        if os.path.exists(path):
            files.append(path)
    if not files:
        raise FileNotFoundError(f"No data files for asset class {asset_class}")
    return sorted(files)
