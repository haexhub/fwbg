"""CLI arguments, configuration, and report production for signal events."""

import os

from fwbg.cli._analyze_phases import _file_symbol, _file_timeframe
from fwbg.core.config import StrategyConfig
from fwbg.data.loader import load_data_aligned
from fwbg.exploration.signal_events import analyze_signal_events, load_signal_events
from fwbg.exploration.exit_analyzer import write_json
from fwbg.research.analysis import analysis_config


def add_signal_event_arguments(parser) -> None:
    group = parser.add_argument_group("descriptive signal event study")
    group.add_argument(
        "--signal-file",
        help="CSV of timestamped long/short/neutral signals, optionally grouped, for descriptive event analysis",
    )
    group.add_argument(
        "--event-horizon",
        type=int,
        help="Number of bars in each descriptive signal-event window, including its start bar",
    )
    group.add_argument(
        "--signal-timezone",
        help="Timezone for naive signal timestamps (offset-aware timestamps need no option)",
    )
    group.add_argument(
        "--sign-permutations",
        type=int,
        default=0,
        help="Optional one-sided label permutations (assumes exchangeable directions, given counts)",
    )
    group.add_argument(
        "--permutation-seed",
        type=int,
        default=0,
        help="Deterministic seed for --sign-permutations (default: 0)",
    )


def validate_signal_event_args(args, parser) -> bool:
    """Validate combinations and return whether the signal study was requested."""
    requested = args.signal_file is not None
    if requested != (args.event_horizon is not None):
        parser.error("--signal-file and --event-horizon must be supplied together")
    if args.event_horizon is not None and args.event_horizon < 1:
        parser.error("--event-horizon must be positive")
    if args.sign_permutations < 0:
        parser.error("--sign-permutations cannot be negative")
    if args.permutation_seed < 0:
        parser.error("--permutation-seed cannot be negative")
    if args.sign_permutations and not requested:
        parser.error("--sign-permutations requires --signal-file and --event-horizon")
    if requested and (args.event_lookback is not None or args.quiet_split is not None):
        parser.error(
            "--signal-file is a separate analysis from range-breakout and quiet studies"
        )
    if requested and (args.asset_class or len(args.asset) != 1):
        parser.error("signal event analysis requires exactly one market OHLC file")
    return requested


def signal_event_config(args, market_file, strategy: StrategyConfig, timeframe, window):
    """Build the fingerprinted configuration for a registered signal study."""
    config = analysis_config(
        "descriptive_signal_event",
        {
            "signal_file": os.path.abspath(args.signal_file),
            "event_horizon": args.event_horizon,
            "signal_timezone": args.signal_timezone,
            "sign_permutations": args.sign_permutations,
            "permutation_seed": args.permutation_seed,
            "measurement": "first_bar_open_at_or_after_signal_to_horizon_close_v1",
        },
        args.event_horizon,
        _file_timeframe(market_file, timeframe),
        datasource=strategy.datasource,
        data_path=os.path.abspath(args.data_path) if args.data_path else None,
        **window,
    )
    config.pop("exit_strategies", None)
    config["analysis"] = "descriptive_signal_event"
    config["signal_event"] = {
        "signal_file": os.path.abspath(args.signal_file),
        "event_horizon": args.event_horizon,
        "signal_timezone": args.signal_timezone,
        "sign_permutations": args.sign_permutations,
        "permutation_seed": args.permutation_seed,
        "measurement": "first_bar_open_at_or_after_signal_to_horizon_close_v1",
    }
    return config


def write_signal_event_report(market_file, signal_file, output, args, window):
    """Produce descriptive signal evidence after register admission."""
    bars = load_data_aligned(
        market_file,
        require_ohlc=True,
        start_date=window["start_date"],
        end_date=window["end_date"],
    )
    if bars is None or bars.empty:
        raise ValueError(f"{market_file} has no OHLC data in the registered window")
    events = load_signal_events(
        signal_file,
        timezone=args.signal_timezone,
        start_date=window["start_date"],
        end_date=window["end_date"],
    )
    result = analyze_signal_events(
        bars,
        events,
        horizon=args.event_horizon,
        end_date=window["end_date"],
        sign_permutations=args.sign_permutations,
        permutation_seed=args.permutation_seed,
    )
    result["market_file"] = os.path.basename(market_file)
    result["signal_file"] = os.path.basename(signal_file)
    result["window"] = {"start": window["start_date"], "end": window["end_date"]}
    os.makedirs(output, exist_ok=True)
    symbol = _file_symbol(market_file)
    write_json(result, os.path.join(output, symbol + ".signal-events.json"))
    print(
        f"Descriptive signal events: {result['included_count']} included; "
        f"{sum(result['excluded'].values())} excluded. No strategy performance calculated."
    )
