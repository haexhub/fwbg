"""The research gate on ``fwbg analyze`` (MFE/MAE exit analysis)."""

import json

import numpy as np
import pandas as pd
import pytest

from fwbg.cli._analyze import run_analyze
from fwbg.cli._analyze_phases import _phase_file_problem
from fwbg.exploration.exit_analyzer import analyze_asset
from fwbg.research.ledger import LEDGER_FILENAME, TrialKind, read_trials
from fwbg.research.runs import GATE_ENV

CUTOFF = "2025-04-30"  # of the gate_register card S-0007


@pytest.fixture
def gated(tmp_path, gate_register, monkeypatch):
    monkeypatch.setenv(GATE_ENV, "on")
    monkeypatch.setenv("FWBG_RESEARCH_DIR", str(gate_register))
    return gate_register


def write_csv(path, start="2025-04-01", n=1200):
    """Hourly bars from *start*; the default runs past the card's cutoff."""
    rng = np.random.default_rng(3)
    dates = pd.date_range(start, periods=n, freq="h")
    close = 100.0 + np.cumsum(rng.standard_normal(n) * 0.3)
    open_ = close + rng.standard_normal(n) * 0.1
    high = np.maximum(open_, close) + abs(rng.standard_normal(n)) * 0.2
    low = np.minimum(open_, close) - abs(rng.standard_normal(n)) * 0.2
    frame = pd.DataFrame(
        {"T": dates, "O": open_, "H": high, "L": low, "C": close, "V": 100}
    )
    frame.to_csv(path, index=False)
    return frame


def analyze(tmp_path, *args):
    csv = tmp_path / "EURUSD_HOUR_1.csv"
    if not csv.exists():
        write_csv(csv)
    run_analyze([str(csv), "--output-dir", str(tmp_path / "out"), *args])
    return json.loads(
        (tmp_path / "out" / "EURUSD_HOUR_1.json").read_text(encoding="utf-8")
    )


def test_analysis_without_research_id_is_refused(tmp_path, gated, capsys):
    with pytest.raises(SystemExit) as exc:
        analyze(tmp_path, "--note", "ranges")
    assert exc.value.code == 2
    assert "--research-id" in capsys.readouterr().err
    assert read_trials(gated / LEDGER_FILENAME) == []
    assert not (tmp_path / "out").exists()


def test_check_validates_without_reading_or_recording(tmp_path, gated, capsys):
    market = tmp_path / "EURUSD_HOUR_1.csv"
    market.write_text("not a market csv; check must not read it", encoding="utf-8")
    output = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        run_analyze(
            [
                str(market),
                "--signal-file",
                str(tmp_path / "missing-signals.csv"),
                "--event-horizon",
                "3",
                "--output-dir",
                str(output),
                "--research-id",
                "S-0007",
                "--note",
                "preflight descriptive event study",
                "--check",
            ]
        )
    assert exc.value.code == 0
    assert "Research gate: allowed (iteration)" in capsys.readouterr().out
    assert read_trials(gated / LEDGER_FILENAME) == []
    assert not output.exists()


def test_analysis_reads_only_data_before_the_cutoff_and_is_recorded(tmp_path, gated):
    result = analyze(tmp_path, "--research-id", "S-0007", "--note", "TP/SL ranges")

    frame = write_csv(tmp_path / "full.csv")
    before = frame[frame["T"] < pd.Timestamp(CUTOFF)]
    before.to_csv(tmp_path / "EURUSD_PRE.csv", index=False)
    assert len(before) < len(frame)
    expected = analyze_asset(str(tmp_path / "EURUSD_PRE.csv"))
    assert result["window"] == {"start": None, "end": CUTOFF}
    assert result["bars_analyzed"] == expected["bars_analyzed"]
    assert result["suggested_grid"] == expected["suggested_grid"]

    [trial] = read_trials(gated / LEDGER_FILENAME)
    assert trial.strategy == "S-0007" and trial.kind is TrialKind.ITERATION
    assert trial.window == {"start": None, "end": CUTOFF}
    assert trial.note == "TP/SL ranges"
    # No strategy was evaluated: the analysis adds nothing to the card's trial count.
    assert trial.metrics == {}
    stored = gated / "configs" / f"{trial.fingerprint.removeprefix('sha256:')}.json"
    config = json.loads(stored.read_text(encoding="utf-8"))
    assert config["symbols"] == ["EURUSD"]
    assert config["strategy"]["analysis"] == "mfe_mae"


def test_analysis_window_past_the_cutoff_is_refused(tmp_path, gated, capsys):
    strategy = tmp_path / "s.json"
    strategy.write_text(json.dumps({"end_date": "2025-05-15"}), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        analyze(
            tmp_path,
            "--strategy-file",
            str(strategy),
            "--research-id",
            "S-0007",
            "--note",
            "ranges",
        )
    assert exc.value.code == 2
    assert "after_cutoff" in capsys.readouterr().err
    assert read_trials(gated / LEDGER_FILENAME) == []
    assert not (tmp_path / "out").exists()


def test_repeating_an_identical_analysis_needs_a_reason(tmp_path, gated, capsys):
    analyze(tmp_path, "--research-id", "S-0007", "--note", "ranges")
    with pytest.raises(SystemExit) as exc:
        analyze(tmp_path, "--research-id", "S-0007", "--note", "again")
    assert exc.value.code == 2
    assert "duplicate_fingerprint" in capsys.readouterr().err

    analyze(
        tmp_path,
        "--research-id",
        "S-0007",
        "--note",
        "again",
        "--reason",
        "new data file",
    )
    assert len(read_trials(gated / LEDGER_FILENAME)) == 2


def test_unknown_card_is_refused(tmp_path, gated, capsys):
    with pytest.raises(SystemExit) as exc:
        analyze(tmp_path, "--research-id", "S-0099", "--note", "ranges")
    assert exc.value.code == 2
    assert "card_not_found" in capsys.readouterr().err


def test_registered_event_window_and_fingerprint(tmp_path, gated):
    path = tmp_path / "EURUSD_HOUR_1.csv"
    frame = write_csv(path)
    out = tmp_path / "out"
    args = [
        str(path),
        "--output-dir",
        str(out),
        "--research-id",
        "S-0007",
        "--note",
        "event",
        "--event-lookback",
        "10",
        "--max-bars",
        "3",
        "--stop-atr",
        "1.0",
        "--target-atr",
        "1.5",
        "--reentry-after-stop",
    ]
    run_analyze(args)
    reports = out / "S-0007"
    report = reports / "T-000001" / "EURUSD_HOUR_1.events.json"
    first = json.loads(report.read_text())
    assert first["window"]["end"] == CUTOFF
    assert first["groups"]["long"]["reference"]["count"] == 29 * 24 - 13 - 3
    assert first["event"]["reentry_after_stop"] is True
    assert "reentry" in first["groups"]["long"]
    assert "suggested_grid" not in first
    with pytest.raises(SystemExit):
        run_analyze(args)
    frame.loc[frame["T"] >= pd.Timestamp(CUTOFF), list("OHLC")] *= 2
    frame.to_csv(path, index=False)
    run_analyze([*args, "--reason", "check cutoff"])
    repeat = reports / "T-000002" / report.name
    assert json.loads(repeat.read_text()) == first
    run_analyze([*args, "--near-atr", "0.5"])
    trials = read_trials(gated / LEDGER_FILENAME)
    assert len(trials) == 3 and all(not trial.metrics for trial in trials)
    assert trials[0].fingerprint != trials[-1].fingerprint
    assert json.loads(report.read_text()) == first
    changed = reports / "T-000003" / report.name
    assert json.loads(changed.read_text())["event"]["near_atr"] == 0.5


@pytest.mark.parametrize(
    "options",
    [
        ["--event-lookback", "0"],
        ["--near-atr", "1"],
        ["--event-lookback", "2", "--near-atr", "nan"],
        ["--event-lookback", "2", "--max-bars", "0"],
        ["--event-lookback", "2", "--stop-atr", "1"],
        ["--event-lookback", "2", "--reentry-after-stop"],
    ],
)
def test_invalid_event_rejected_before_registration(tmp_path, gated, options):
    with pytest.raises(SystemExit):
        analyze(tmp_path, "--research-id", "S-0007", "--note", "event", *options)
    assert not read_trials(gated / LEDGER_FILENAME)


@pytest.mark.parametrize("collision", [False, True])
def test_event_failure_is_recorded_without_overwrite(tmp_path, gated, collision):
    from fwbg.research.ledger import TrialStatus
    from fwbg.research.pending import read_pending

    report = tmp_path / "out/S-0007/T-000001/EURUSD_HOUR_1.events.json"
    if collision:
        report.parent.mkdir(parents=True)
        report.write_text("other register")
    else:
        (tmp_path / "EURUSD_HOUR_1.csv").write_text("Time,Close\n2025-04-01,101\n")
    with pytest.raises((ValueError, SystemExit, FileExistsError)):
        analyze(
            tmp_path,
            "--research-id",
            "S-0007",
            "--note",
            "event",
            "--event-lookback",
            "10",
        )
    (trial,) = read_trials(gated / LEDGER_FILENAME)
    assert trial.status is TrialStatus.FAILED and not trial.metrics
    assert read_pending(gated) == []
    if collision:
        assert report.read_text() == "other register"


@pytest.mark.parametrize(
    "extra,name",
    [
        ([], "quiet_phase"),
        (["--swing-range"], "swing_range"),
        (["--triangle"], "triangle"),
        (["--channel"], "channel"),
    ],
)
def test_phase_study_is_one_trial_over_all_assets_before_the_cutoff(
    tmp_path, gated, extra, name
):
    files = [tmp_path / "EURUSD_HOUR.csv", tmp_path / "GBPUSD_HOUR.csv"]
    for path in files:
        write_csv(path, start="2024-06-01", n=9000)
    run_analyze(
        [
            *map(str, files),
            *extra,
            "--quiet-split",
            "2025-01-01",
            "--resample",
            "HOUR_4",
            "--max-bars",
            "6",
            "--output-dir",
            str(tmp_path / "out"),
            "--research-id",
            "S-0007",
            "--note",
            "quiet phases",
        ]
    )
    [trial] = read_trials(gated / LEDGER_FILENAME)
    assert trial.window == {"start": None, "end": CUTOFF}
    report = tmp_path / "out" / "S-0007" / trial.trial_id / f"{name}.json"
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["symbols"] == ["EURUSD", "GBPUSD"]
    assert result["window"]["end"] == CUTOFF
    stored = gated / "configs" / f"{trial.fingerprint.removeprefix('sha256:')}.json"
    config = json.loads(stored.read_text(encoding="utf-8"))
    assert config["symbols"] == ["EURUSD", "GBPUSD"]
    assert config["strategy"]["analysis"] == name
    assert config["strategy"]["timeframe"] == "HOUR_4"
    assert config["strategy"]["study"]["split"] == "2025-01-01"


def test_registered_signal_event_analysis_applies_cutoff_and_records(tmp_path, gated):
    market = tmp_path / "EURUSD_HOUR_1.csv"
    write_csv(market)
    signals = tmp_path / "events.csv"
    signals.write_text(
        "timestamp,direction,event_id\n"
        "2025-04-02T00:00:00Z,long,before\n"
        "2025-05-01T00:00:00Z,short,after\n",
        encoding="utf-8",
    )
    output = tmp_path / "signal-out"
    run_analyze(
        [
            str(market),
            "--signal-file",
            str(signals),
            "--event-horizon",
            "3",
            "--sign-permutations",
            "1000",
            "--output-dir",
            str(output),
            "--research-id",
            "S-0007",
            "--note",
            "measure a predeclared timestamped event response",
        ]
    )

    report = next(output.glob("S-0007/T-*/EURUSD.signal-events.json"))
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["event_count"] == 1
    assert result["included_count"] == 1
    assert result["window"] == {"start": None, "end": CUTOFF}
    assert result["sign_permutation"]["permutations"] == 1000
    [trial] = read_trials(gated / LEDGER_FILENAME)
    assert trial.window == {"start": None, "end": CUTOFF}
    assert trial.note == "measure a predeclared timestamped event response"
    assert trial.metrics == {}
    config = json.loads(
        (
            gated / "configs" / f"{trial.fingerprint.removeprefix('sha256:')}.json"
        ).read_text(encoding="utf-8")
    )
    assert config["strategy"]["signal_event"]["signal_file"] == str(signals.resolve())
    assert config["strategy"]["signal_event"]["event_horizon"] == 3
    assert config["strategy"]["signal_event"]["sign_permutations"] == 1000
    assert config["strategy"]["signal_event"]["permutation_seed"] == 0


def test_signal_event_analysis_is_gated_before_signal_file_read(
    tmp_path, gated, capsys
):
    market = tmp_path / "EURUSD_HOUR_1.csv"
    write_csv(market)
    with pytest.raises(SystemExit) as exc:
        run_analyze(
            [
                str(market),
                "--signal-file",
                str(tmp_path / "does-not-exist.csv"),
                "--event-horizon",
                "3",
                "--output-dir",
                str(tmp_path / "signal-out"),
                "--note",
                "must be denied before reading signal input",
            ]
        )
    assert exc.value.code == 2
    assert "missing_research_id" in capsys.readouterr().err
    assert not (tmp_path / "signal-out").exists()


@pytest.mark.parametrize(
    "extra", [["other.csv"], ["--resample", "HOUR_4"], ["--quiet-split", "soon"]]
)
def test_quiet_options_are_checked_before_anything_is_recorded(tmp_path, gated, extra):
    with pytest.raises(SystemExit) as exc:
        analyze(tmp_path, *extra, "--research-id", "S-0007", "--note", "x")
    assert exc.value.code == 2
    assert read_trials(gated / LEDGER_FILENAME) == []


PHASE = ["--quiet-split", "2025-01-01", "--research-id", "S-0007", "--note", "x"]


@pytest.mark.parametrize(
    "names,extra",
    [
        (["EURUSD_HOUR", "EURUSD_HOUR_4"], ["--resample", "HOUR_4"]),
        (["EURUSD_HOUR", "GBPUSD_DAY"], []),
        (["EURUSD_DAY"], ["--resample", "HOUR_4"]),
        (["EURUSD_HOUR"], ["--quiet-rank", "20"]),
        (["EURUSD_HOUR"], ["--channel", "--quiet-rank", "0.1"]),
    ],
)
def test_inconsistent_phase_studies_are_refused_before_recording(
    tmp_path, gated, names, extra
):
    files = [tmp_path / f"{name}.csv" for name in names]
    for path in files:
        write_csv(path)
    with pytest.raises(SystemExit) as exc:
        run_analyze([*map(str, files), *PHASE, *extra])
    assert exc.value.code == 2
    assert read_trials(gated / LEDGER_FILENAME) == []


@pytest.mark.parametrize(
    "study,extra,tests",
    [
        ("--channel", [], 21),
        ("--channel", ["--quiet-tests", "119"], 119),
        ("--triangle", [], 16),
        ("--swing-range", [], 16),
    ],
)
def test_a_study_keeps_its_number_of_tests(tmp_path, gated, study, extra, tests):
    path = tmp_path / "EURUSD_HOUR.csv"
    write_csv(path, start="2024-06-01", n=9000)
    run_analyze(
        [
            str(path),
            study,
            "--max-bars",
            "6",
            "--output-dir",
            str(tmp_path / "out"),
            *PHASE,
            *extra,
        ]
    )
    [trial] = read_trials(gated / LEDGER_FILENAME)
    stored = gated / "configs" / f"{trial.fingerprint.removeprefix('sha256:')}.json"
    config = json.loads(stored.read_text(encoding="utf-8"))
    assert config["strategy"]["study"]["tests"] == tests


@pytest.mark.parametrize(
    "names,extra",
    [
        (["EURUSD"], ["--resample", "HOUR_4"]),
    ],
)
def test_a_file_name_without_a_timeframe_is_not_judged(tmp_path, gated, names, extra):
    files = [tmp_path / f"{name}.csv" for name in names]
    for path in files:
        write_csv(path, start="2024-06-01", n=9000)
    run_analyze(
        [
            *map(str, files),
            *PHASE,
            *extra,
            "--max-bars",
            "6",
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert len(read_trials(gated / LEDGER_FILENAME)) == 1


def test_an_unknown_file_name_suffix_is_refused():
    for resample in (None, "HOUR_4"):
        assert _phase_file_problem(["EURUSD_HOUR_bid.csv"], resample)


@pytest.mark.parametrize(
    "files",
    [
        ["EURUSD.csv", "GBPUSD_HOUR_4.csv"],
        ["GBPUSD_HOUR_4.csv", "EURUSD.csv"],
    ],
)
def test_named_and_unnamed_files_need_a_resample(files):
    assert _phase_file_problem(files, None)
    assert _phase_file_problem(files, "DAY_1") is None


@pytest.mark.parametrize("split", ["NaT", "2025-01-01T00:00:00Z"])
def test_a_split_that_is_no_plain_date_is_refused(tmp_path, gated, split):
    with pytest.raises(SystemExit) as exc:
        analyze(
            tmp_path, "--quiet-split", split, "--research-id", "S-0007", "--note", "x"
        )
    assert exc.value.code == 2
    assert read_trials(gated / LEDGER_FILENAME) == []
