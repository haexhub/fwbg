"""Studies that pool several markets: their files and their report."""

import argparse
import os
from pathlib import Path

from fwbg_sdk.enums import Timeframe

from fwbg.data.loader import load_data_aligned
from fwbg.data.resample import resample_ohlcv
from fwbg.exploration.channel import ChannelStudy, analyze_channels, daily_bars
from fwbg.exploration.exit_analyzer import write_json
from fwbg.exploration.phase_filter import (
    PhaseFilterStudy,
    analyze_phase_filter,
    format_phase_filter,
)
from fwbg.exploration.quiet import (
    QuietStudy,
    analyze_quiet_phases,
    format_comparisons,
    format_quiet_phases,
)
from fwbg.exploration.swing_range import SwingRangeStudy, analyze_swing_ranges
from fwbg.exploration.triangle import TriangleStudy, analyze_triangles

PhaseStudy = (
    QuietStudy | SwingRangeStudy | PhaseFilterStudy | TriangleStudy | ChannelStudy
)


def _file_symbol(path):
    return os.path.basename(path).removesuffix(".csv").partition("_")[0].upper()


def _file_timeframe(path, default):
    """The timeframe a ``SYMBOL_TIMEFRAME.csv`` file name states, else *default*."""
    return os.path.basename(path).removesuffix(".csv").partition("_")[2] or default


def _stated_timeframe(path: str) -> Timeframe | None:
    """The timeframe the file name states, if it states a readable one."""
    try:
        return Timeframe.from_str(_file_timeframe(path, ""))
    except ValueError:
        return None


def _phase_file_problem(files: list[str], resample: str | None) -> str | None:
    """Why these files cannot be studied together, if they cannot."""
    symbols = [_file_symbol(path) for path in files]
    if len(set(symbols)) < len(symbols):
        return "a study takes one file per symbol"
    frames = [_stated_timeframe(path) for path in files]
    if resample is None:
        if len(set(frames)) > 1:
            return "files of different or unstated timeframes require --resample"
        return None
    target = Timeframe.from_str(resample).minutes
    if any(f is not None and f.minutes > target for f in frames):
        return "--resample cannot build bars finer than those of the files"
    return None


def _study_name(study: PhaseStudy) -> str:
    if isinstance(study, PhaseFilterStudy):
        return "phase_filter"
    if isinstance(study, TriangleStudy):
        return "triangle"
    if isinstance(study, ChannelStudy):
        return "channel"
    return "swing_range" if isinstance(study, SwingRangeStudy) else "quiet_phase"


def _write_quiet_report(
    files: list[str],
    output: Path,
    study: PhaseStudy,
    args: argparse.Namespace,
    window: dict[str, str | None],
) -> None:
    markets = {}
    for path in files:
        prices = load_data_aligned(path, require_ohlc=True, **window)
        if prices is None or prices.empty:
            raise ValueError(f"{path} has no data in the window {window}")
        if not prices.index.is_monotonic_increasing or not prices.index.is_unique:
            raise ValueError(f"{path}: the study requires unique ordered timestamps")
        if args.resample == "DAY_1" and isinstance(study, ChannelStudy):
            prices = daily_bars(prices)
        elif args.resample:
            prices = resample_ohlcv(prices, args.resample)
        markets[_file_symbol(path)] = prices
    if isinstance(study, SwingRangeStudy):
        result = analyze_swing_ranges(markets, study, args.max_bars)
        text = format_comparisons(result)
    elif isinstance(study, TriangleStudy):
        result = analyze_triangles(markets, study, args.max_bars)
        text = format_comparisons(result)
    elif isinstance(study, ChannelStudy):
        result = analyze_channels(markets, study, args.max_bars)
        text = format_comparisons(result)
    elif isinstance(study, PhaseFilterStudy):
        result = analyze_phase_filter(markets, study, args.max_bars)
        text = format_phase_filter(result)
    else:
        result = analyze_quiet_phases(markets, study, args.max_bars)
        text = format_quiet_phases(result)
    result["window"] = {"start": window["start_date"], "end": window["end_date"]}
    print(text)
    out_path = output / f"{_study_name(study)}.json"
    write_json(result, out_path)
    print(f"\n  -> {out_path}")
