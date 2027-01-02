"""Research-register gate for the portfolio commands (``run``, ``search``, ``swing-study``, ``select``).

Like ``fwbg analyze``, each command is put on record before it reads price data
and sees only data before the card's holdout cutoff. ``run``, ``search`` and
``select`` read an open-ended price history, so their window is clamped to the cutoff;
``swing-study`` states its window in the protocol, so a protocol that reaches
past the cutoff is refused (clamping it would change the frozen design).
``select --holdout`` is the exception: it is recorded as the card's holdout look
and trades only from the cutoff on; earlier rows serve as history.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd

from fwbg.api.workspace import get_research_dir
from fwbg.research.analysis import holdout_cutoff, record_analysis
from fwbg.research.card import CARD_ID_RE, load_card
from fwbg.research.gate import Denial, DenialCode, check
from fwbg.research.ledger import LEDGER_FILENAME, read_trials
from fwbg.research.runs import (
    GATE_ENV,
    GateDenied,
    gate_enabled,
    pending_holdout_looks,
    running_duplicates,
)
from fwbg.research.study import _request, register_holdout_look

from .selection_run import check_holdout_inputs


class DataWindow(NamedTuple):
    """What a gated command may read and, for a holdout look, where trading starts."""

    end_date: str | None = None  # exclusive; None: the command's own window holds
    holdout_start: str | None = None


def add_research_arguments(parser: argparse.ArgumentParser) -> None:
    """The research flags every gated portfolio command takes."""
    group = parser.add_argument_group("research register")
    group.add_argument(
        "--research-id", metavar="S-NNNN", help="research card this run serves"
    )
    group.add_argument(
        "--note", help="one line: what changed since the last iteration and why"
    )
    group.add_argument("--reason", help="why an identical configuration runs again")
    group.add_argument(
        "--check",
        action="store_true",
        help="check the research gate without recording a trial or running the study",
    )


def gate_portfolio_command(args: argparse.Namespace) -> DataWindow:
    """Record the command and return the window its data may reach.

    The window is open when the gate is switched off (test suite only) or the
    command's own window already ends before the cutoff.

    Raises:
        SystemExit: code 2 when the register refuses the command or the inputs
            needed to describe it cannot be read.
    """
    holdout = getattr(args, "holdout", False)
    checking = getattr(args, "check", False)
    if not gate_enabled():
        if holdout or checking:
            print(
                "Portfolio error: --holdout/--check need the register", file=sys.stderr
            )
            raise SystemExit(2)
        print(
            f"Warning: {GATE_ENV}=off - this portfolio run is neither gated nor recorded",
            file=sys.stderr,
        )
        return DataWindow()
    try:
        config, symbols = _describe(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(
            f"Portfolio error: cannot describe the run for the register: {error}",
            file=sys.stderr,
        )
        raise SystemExit(2) from None
    try:
        if checking:
            _check_portfolio_request(args, config, symbols)
            print("Research check: allowed; no trial recorded")
            return DataWindow()
        if holdout:
            cutoff = holdout_cutoff(args.research_id or "")
            config["end_date"] = check_holdout_inputs(args.config, args.output, cutoff)
            trial = register_holdout_look(
                args.research_id, config, symbols, args.note, reason=args.reason
            )
            window = {"end_date": config["end_date"]}
        else:
            trial, window = record_analysis(
                args.research_id, config, symbols, args.note, reason=args.reason
            )
    except GateDenied as exc:
        print("Research gate refused the portfolio run:", file=sys.stderr)
        for denial in exc.denials:
            print(f"  - [{denial.code.value}] {denial.message}", file=sys.stderr)
        raise SystemExit(2) from None
    except (OSError, ValueError, KeyError, TypeError) as error:
        if not holdout:
            raise
        print(f"Portfolio error: the look was not counted: {error}", file=sys.stderr)
        raise SystemExit(2) from None
    print(
        f"Research: recorded as {trial.trial_id} of {trial.strategy}; "
        f"data before {window['end_date']} (end exclusive)"
    )
    if holdout:
        print(f"Research: holdout look, trading from {cutoff}")
        return DataWindow(window["end_date"], cutoff)
    return DataWindow(None if args.command == "swing-study" else window["end_date"])


def _check_portfolio_request(
    args: argparse.Namespace, config: dict[str, Any], symbols: list[str]
) -> None:
    """Apply the same register decision as a run without writing a trial."""
    research_dir = get_research_dir(create=False)
    card = None
    research_id = args.research_id
    holdout = getattr(args, "holdout", False)
    if not research_id:
        raise GateDenied(
            [Denial(DenialCode.MISSING_RESEARCH_ID, "a research id is required")]
        )
    if research_id and CARD_ID_RE.fullmatch(research_id):
        card = load_card(research_dir, research_id)
    if holdout:
        cutoff = holdout_cutoff(research_id)
        config["end_date"] = check_holdout_inputs(args.config, args.output, cutoff)
    elif args.command in {"run", "search", "select"}:
        config["end_date"] = holdout_cutoff(research_id)
    request = _request(
        research_id, config, symbols, args.note, args.reason, holdout=holdout
    )
    trials = read_trials(research_dir / LEDGER_FILENAME)
    decision = check(card, request, trials)
    denials = list(decision.denials)
    denials.extend(running_duplicates(research_dir, decision.fingerprint, args.reason))
    if holdout and not (args.reason and args.reason.strip()):
        denials.extend(pending_holdout_looks(research_dir, research_id))
    if denials:
        raise GateDenied(denials)


def _describe(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    """The configuration the register fingerprints, and the symbols the command evaluates."""
    if args.command == "run":
        config_path: Path = args.config
        config = _read_json(config_path)
        digest = _file_digest(config_path.parent / config["prices"])
        described = {
            "analysis": "portfolio_run",
            "timeframe": "DAY",
            "config": _without_name(config),
            "cost_multiplier": args.cost_multiplier,
            "prices_sha256": digest,
        }
        return described, _symbols(config)
    if args.command == "select":
        if args.output.exists():
            raise ValueError(f"output already exists: {args.output}")
        config = _read_json(args.config)
        described = {
            "analysis": "portfolio_select",
            "timeframe": "DAY",
            "config": _without_name(config),
            **{
                f"{name}_sha256": _file_digest(args.config.parent / config[name])
                for name in ("prices", "signals", "exits", "benchmark")
            },
        }
        # The universe holds thousands of names; the price digest pins them. The
        # config's name must stay out: symbols are part of the fingerprint.
        return described, ["UNIVERSE"]
    if args.command == "search":
        protocol = _read_json(args.protocol)
        base_path = args.protocol.parent / protocol["base_config"]
        base = _read_json(base_path)
        described = {
            "analysis": "portfolio_search",
            "timeframe": "DAY",
            "protocol": protocol,
            "base_config": _without_name(base),
            "prices_sha256": _file_digest(base_path.parent / base["prices"]),
        }
        return described, _symbols(base)
    protocol = _read_json(args.protocol)
    manifest = (
        args.protocol.parent / protocol["data_directory"]
    ).resolve() / "manifest.json"
    described = {
        "analysis": "portfolio_swing_study",
        "timeframe": "DAY",
        "protocol": protocol,
        "data_manifest_sha256": _file_digest(manifest),
        "start_date": protocol["warmup_start"],
        # The protocol slices bars with .loc[..evaluation_end], inclusive; the gate's end is exclusive.
        "end_date": _day_after(protocol["evaluation_end"]),
    }
    return described, [market["symbol"] for market in protocol["markets"]]


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _without_name(config: Mapping[str, Any]) -> dict[str, Any]:
    """Renaming a config must not make it look new."""
    return {key: value for key, value in config.items() if key != "name"}


def _symbols(config: Mapping[str, Any]) -> list[str]:
    weights = config["weights"]
    if not isinstance(weights, Mapping):
        raise ValueError("weights must be an object mapping assets to weights")
    return [str(asset) for asset in weights]


def _day_after(value: object) -> object:
    """``value`` plus one day as YYYY-MM-DD; anything unparsable is left for the gate to refuse."""
    if not isinstance(value, str):
        return value
    try:
        return (pd.Timestamp(value).date() + timedelta(days=1)).isoformat()
    except (ValueError, TypeError):
        return value


def clamp_prices(prices: pd.DataFrame, end_date: str | None) -> pd.DataFrame:
    """Prices before *end_date* (exclusive); all of them when it is ``None``."""
    if end_date is None:
        return prices
    return prices.loc[prices.index < pd.Timestamp(end_date)]


__all__: Sequence[str] = (
    "DataWindow",
    "add_research_arguments",
    "clamp_prices",
    "gate_portfolio_command",
)
