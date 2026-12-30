"""Register diagnostics before analysis. Strategy results belong to the gated runner."""

from __future__ import annotations

import copy
import os
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from fwbg_sdk.enums import Timeframe

from fwbg.api.workspace import get_research_dir
from fwbg.core.git_env import source_dir
from fwbg.core.presets import resolve_presets
from fwbg.research.backfill import STUDY_PREFIX
from fwbg.research.card import CARD_ID_RE, CardError, ResearchCard, load_card
from fwbg.research.fingerprint import FINGERPRINT_VERSION, canonical_config
from fwbg.research.gate import Denial, DenialCode, RunRequest, check
from fwbg.research.ledger import (
    LEDGER_FILENAME,
    LedgerError,
    Trial,
    TrialStatus,
    append_trial,
    next_trial_id,
    read_trials,
    readable_line,
)
from fwbg.research.legacy import run_code, run_window
from fwbg.research.pending import PendingError, PendingRun, finish, write_pending
from fwbg.research.repo import (
    REGISTER_PATHS,
    ResearchRepoError,
    commit_register,
    register_lock,
    store_config,
)
from fwbg.research.runs import (
    GateDenied,
    pending_holdout_looks,
    record_stale,
    run_id_denials,
    running_duplicates,
    warn_uncommitted,
)
from fwbg.results.storage import get_git_info


def register_trial(
    research_id: str,
    config: Mapping[str, Any],
    symbols: Sequence[str],
    metrics: Mapping[str, Mapping[str, float | int | None]],
    note: str,
    *,
    reason: str | None = None,
    failed: bool = False,
    run_id: str | None = None,
    research_dir: Path | None = None,
    holdout: bool = False,
    event_reports: tuple[Path, Callable[[Path], None]] | None = None,
) -> Trial:
    """Keep the legacy signature so old callers receive an actionable refusal."""
    if holdout or not isinstance(metrics, Mapping) or metrics:
        message = (
            "Study imports of performance or holdout results are disabled. "
            "Use the registered FWBG strategy or portfolio runner for backtests "
            "and fwbg analyze for descriptive diagnostics."
        )
        raise GateDenied([Denial(DenialCode.INVALID_CONFIG, message)])
    if research_dir is None:
        research_dir = get_research_dir(create=False)
    request = _request(research_id, config, symbols, note, reason)
    status = TrialStatus.FAILED if failed else TrialStatus.OK
    code = run_code({"git": get_git_info(source_dir())})
    try:
        with register_lock(research_dir):
            return _record(research_dir, request, status, run_id, code, event_reports)
    except (OSError, CardError, LedgerError, PendingError, ResearchRepoError) as exc:
        # ponytail: an OSError while append_trial flushes its line reports the register
        # unreadable although the trial may be stored; check `research show` before retrying.
        denial = Denial(DenialCode.REGISTER_UNREADABLE, f"research register: {exc}")
        raise GateDenied([denial]) from exc


def register_holdout_look(
    research_id: str,
    config: Mapping[str, Any],
    symbols: Sequence[str],
    note: str,
    *,
    reason: str | None = None,
) -> Trial:
    """Count the card's holdout as looked at, before the caller reads any of it.

    For registered runners that evaluate the holdout themselves; it takes no
    metrics, so results still cannot be imported. A look that crashes later
    stays counted: it may already have shown results.

    Raises:
        GateDenied: the register refused the look; nothing was recorded.
    """
    research_dir = get_research_dir(create=False)
    request = _request(research_id, config, symbols, note, reason, holdout=True)
    code = run_code({"git": get_git_info(source_dir())})
    try:
        with register_lock(research_dir):
            return _record(research_dir, request, TrialStatus.OK, None, code, None)
    except (OSError, CardError, LedgerError, PendingError, ResearchRepoError) as exc:
        denial = Denial(DenialCode.REGISTER_UNREADABLE, f"research register: {exc}")
        raise GateDenied([denial]) from exc


def _request(
    research_id: str,
    config: Mapping[str, Any],
    symbols: Sequence[str],
    note: str,
    reason: str | None,
    *,
    holdout: bool = False,
) -> RunRequest:
    """The gate request for *config*, comparable with a CLI run's; raises :class:`GateDenied`."""
    end = config.get("end_date")
    if not isinstance(end, str) or not end.strip():
        message = (
            "a study trial must state the end_date of the data it evaluated "
            "as a YYYY-MM-DD string"
        )
        raise GateDenied([Denial(DenialCode.INVALID_WINDOW, message)])
    if isinstance(symbols, str) or not all(
        isinstance(symbol, str) for symbol in symbols
    ):
        message = f"symbols must be a list of symbol strings, not {symbols!r}"
        raise GateDenied([Denial(DenialCode.INVALID_CONFIG, message)])
    try:
        # Like prepare_metadata, without a default timeframe: a study states its own.
        metadata = resolve_presets(config)
    except (OSError, ValueError) as exc:
        message = f"configuration cannot be prepared: {exc}"
        raise GateDenied([Denial(DenialCode.INVALID_CONFIG, message)]) from exc
    timeframe = metadata.get("timeframe")
    try:
        if not isinstance(timeframe, str):
            # A CLI run always fingerprints one; without it no duplicate would ever match.
            raise ValueError(
                f"a study trial must state its timeframe, not {timeframe!r}"
            )
        metadata["timeframe"] = Timeframe.from_str(timeframe).canonical
    except ValueError as exc:
        message = f"configuration cannot be prepared: {exc}"
        raise GateDenied([Denial(DenialCode.INVALID_CONFIG, message)]) from exc
    canonical = tuple(sorted({symbol.upper() for symbol in symbols}))
    return RunRequest(research_id, metadata, canonical, note, reason, holdout=holdout)


def _run_id_denials(
    research_dir: Path, run_id: str, trials: Sequence[Trial]
) -> list[Denial]:
    """The CLI's run-id rules; ``study:`` ids belong to the backfill."""
    if run_id.startswith(STUDY_PREFIX):
        message = f"run id {run_id!r} uses the prefix {STUDY_PREFIX!r} reserved for the backfill"
        return [Denial(DenialCode.INVALID_RUN_ID, message)]
    return run_id_denials(research_dir, run_id, trials)


def _record(
    research_dir: Path,
    request: RunRequest,
    status: TrialStatus,
    run_id: str | None,
    code: Mapping[str, Any],
    event_reports: tuple[Path, Callable[[Path], None]] | None,
) -> Trial:
    record_stale(
        research_dir
    )  # a killed run's trial must count before this one is gated
    card: ResearchCard | None = None
    if request.research_id is not None and CARD_ID_RE.fullmatch(request.research_id):
        card = load_card(research_dir, request.research_id)
    trials = read_trials(research_dir / LEDGER_FILENAME)
    decision = check(card, request, trials)
    denials = list(decision.denials)
    if run_id is not None:
        denials += _run_id_denials(research_dir, run_id, trials)
    denials += running_duplicates(research_dir, decision.fingerprint, request.reason)
    if request.holdout and not (request.reason and request.reason.strip()):
        denials += pending_holdout_looks(research_dir, request.research_id)
    if denials:
        raise GateDenied(denials)
    assert (
        card is not None and decision.fingerprint is not None
    )  # allowed decisions have both
    metadata = copy.deepcopy(dict(decision.effective_metadata))
    trial = Trial(
        strategy=card.id,
        run_id=run_id,
        kind=decision.kind,
        status=status,
        ts=datetime.now().isoformat(timespec="seconds"),
        fingerprint=decision.fingerprint,
        fingerprint_version=FINGERPRINT_VERSION,
        criteria_hash=card.criteria_hash,
        holdout_cutoff=card.holdout_cutoff,
        code=code,
        window=run_window(metadata),
        note=request.note,
        reason=request.reason if request.reason and request.reason.strip() else None,
    )
    try:
        # The id is a stand-in: append_trial assigns the real one.
        readable_line(replace(trial, trial_id="T-000001"))
    except ValueError as exc:
        message = f"trial cannot be stored: {exc}"
        raise GateDenied([Denial(DenialCode.INVALID_CONFIG, message)]) from exc
    config = canonical_config(metadata, request.symbols)
    if event_reports is not None:
        # Keep the lock through publication so append_trial assigns this exact ID.
        root, produce = event_reports
        output = root.absolute() / card.id / next_trial_id(trials)
        event_id = run_id or f"event-{uuid.uuid4().hex}"
        pending = PendingRun(
            run_id=event_id,
            run_dir=output,
            pid=os.getpid(),
            trial=replace(trial, run_id=event_id, status=TrialStatus.FAILED),
            config=config,
            diagnostic=True,
        )
        write_pending(research_dir, pending)
        complete = False
        try:
            output.mkdir(parents=True, exist_ok=False)
            produce(output)
            complete = status is TrialStatus.OK
        except OSError as exc:
            raise ValueError(
                f"Cannot create event reports under {output}: {exc}"
            ) from exc
        finally:
            stored = finish(research_dir, pending, reports_complete=complete)
            _commit(research_dir, stored)
        return stored
    # Config first: the ledger must never name a fingerprint without its config.
    store_config(research_dir, decision.fingerprint, config)
    stored = append_trial(research_dir / LEDGER_FILENAME, trial)
    _commit(research_dir, stored)
    return stored


def _commit(research_dir: Path, stored: Trial) -> None:
    try:
        commit_register(
            research_dir,
            REGISTER_PATHS,
            f"trial {stored.trial_id}: {stored.strategy} study",
        )
    except ResearchRepoError as exc:
        warn_uncommitted(str(stored.trial_id), exc)
