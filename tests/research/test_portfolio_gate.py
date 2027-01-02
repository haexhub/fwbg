"""The research gate on ``fwbg.portfolio.cli`` (run, search, swing-study, select)."""

import json

import numpy as np
import pandas as pd
import pytest

from fwbg.portfolio import cli
from fwbg.research.card import load_card
from fwbg.research.commands import _holdout_lines
from fwbg.research.ledger import LEDGER_FILENAME, TrialKind, read_trials
from fwbg.research.runs import GATE_ENV

CUTOFF = "2025-04-30"  # of the gate_register card S-0007


@pytest.fixture
def gated(gate_register, monkeypatch):
    monkeypatch.setenv(GATE_ENV, "on")
    monkeypatch.setenv("FWBG_RESEARCH_DIR", str(gate_register))
    return gate_register


def write_run_inputs(tmp_path, name="config.json"):
    """Daily prices from 2024 into 2025-12, beyond the card's cutoff, and a config for them."""
    dates = pd.bdate_range("2024-01-01", "2025-12-31")
    prices = pd.DataFrame({"A": 100.0 + np.arange(len(dates)), "B": 100.0}, index=dates)
    prices.rename_axis("date").to_csv(tmp_path / "prices.csv")
    config = {
        "schema_version": 1,
        "name": "gate test",
        "base_currency": "EUR",
        "price_basis": "total_return",
        "prices": "prices.csv",
        "weights": {"A": 0.5, "B": 0.5},
        "equity_benchmark": "A",
        "lookback_months": 2,
        "one_way_cost_bps": 5,
        "split_date": "2024-12-01",
    }
    path = tmp_path / name
    path.write_text(json.dumps(config))
    return path


def run(path, output, *extra):
    cli.main(["run", "--config", str(path), "--output", str(output), *extra])


def test_run_without_research_id_is_refused_before_it_reads_data(
    tmp_path, gated, capsys
):
    config = write_run_inputs(tmp_path)
    with pytest.raises(SystemExit) as exc:
        run(config, tmp_path / "out", "--note", "trend")
    assert exc.value.code == 2
    assert "missing_research_id" in capsys.readouterr().err
    assert read_trials(gated / LEDGER_FILENAME) == []
    assert not (tmp_path / "out").exists()


def test_run_reads_only_data_before_the_cutoff_and_is_recorded(tmp_path, gated):
    config = write_run_inputs(tmp_path)
    run(config, tmp_path / "out", "--research-id", "S-0007", "--note", "trend 2m")

    equity = pd.read_csv(tmp_path / "out" / "equity.csv", index_col=0, parse_dates=True)
    assert equity.index.max() < pd.Timestamp(CUTOFF)
    assert equity.index.max() >= pd.Timestamp("2025-04-01")
    report = json.loads((tmp_path / "out" / "results.json").read_text())
    assert report["data_end_exclusive"] == CUTOFF

    [trial] = read_trials(gated / LEDGER_FILENAME)
    assert trial.strategy == "S-0007" and trial.kind is TrialKind.ITERATION
    assert trial.note == "trend 2m" and trial.metrics == {}
    assert trial.window["end"] == CUTOFF


def test_identical_run_needs_a_reason_and_a_rename_does_not_make_it_new(
    tmp_path, gated, capsys
):
    config = write_run_inputs(tmp_path)
    run(config, tmp_path / "one", "--research-id", "S-0007", "--note", "first")
    renamed = json.loads(config.read_text()) | {"name": "another name"}
    config.write_text(json.dumps(renamed))
    with pytest.raises(SystemExit) as exc:
        run(config, tmp_path / "two", "--research-id", "S-0007", "--note", "again")
    assert exc.value.code == 2
    assert "duplicate_fingerprint" in capsys.readouterr().err
    run(
        config,
        tmp_path / "three",
        "--research-id",
        "S-0007",
        "--note",
        "again",
        "--reason",
        "x",
    )
    assert len(read_trials(gated / LEDGER_FILENAME)) == 2


def test_a_different_cost_multiplier_is_a_different_run(tmp_path, gated):
    config = write_run_inputs(tmp_path)
    args = ("--research-id", "S-0007", "--note", "costs")
    run(config, tmp_path / "one", *args)
    run(config, tmp_path / "two", *args, "--cost-multiplier", "2")
    assert len(read_trials(gated / LEDGER_FILENAME)) == 2


def test_search_is_gated_and_gets_the_cutoff_as_its_data_end(
    tmp_path, gated, monkeypatch, capsys
):
    config = write_run_inputs(tmp_path)
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({"base_config": config.name, "candidates": []}))
    seen = {}

    def fake_search(path, output, end_date=None):
        seen["end_date"] = end_date

    monkeypatch.setattr("fwbg.portfolio.search.run_search", fake_search)
    argv = ["search", "--protocol", str(protocol), "--output", str(tmp_path / "out")]
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2 and "missing_research_id" in capsys.readouterr().err
    assert seen == {}

    cli.main([*argv, "--research-id", "S-0007", "--note", "search"])
    assert seen == {"end_date": CUTOFF}
    [trial] = read_trials(gated / LEDGER_FILENAME)
    assert trial.strategy == "S-0007"


def swing_protocol(tmp_path, evaluation_end):
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    (data / "manifest.json").write_text("{}")
    protocol = tmp_path / "swing.json"
    protocol.write_text(
        json.dumps(
            {
                "data_directory": "data",
                "warmup_start": "2015-01-01",
                "evaluation_start": "2016-01-01",
                "evaluation_end": evaluation_end,
                "markets": [{"symbol": "DAX"}],
            }
        )
    )
    return protocol


def test_swing_study_past_the_cutoff_is_refused(tmp_path, gated, monkeypatch, capsys):
    called = []
    monkeypatch.setattr(
        "fwbg.portfolio.swing_study.run_swing_study", lambda *a: called.append(a)
    )
    protocol = swing_protocol(tmp_path, "2025-12-31")
    argv = [
        "swing-study",
        "--protocol",
        str(protocol),
        "--output",
        str(tmp_path / "out"),
    ]
    with pytest.raises(SystemExit) as exc:
        cli.main([*argv, "--research-id", "S-0007", "--note", "swing"])
    assert exc.value.code == 2
    assert "after_cutoff" in capsys.readouterr().err
    assert called == [] and read_trials(gated / LEDGER_FILENAME) == []


def test_swing_study_ending_before_the_cutoff_is_recorded_and_runs(
    tmp_path, gated, monkeypatch
):
    called = []
    monkeypatch.setattr(
        "fwbg.portfolio.swing_study.run_swing_study", lambda *a: called.append(a)
    )
    protocol = swing_protocol(tmp_path, "2025-04-29")
    cli.main(
        [
            "swing-study",
            "--protocol",
            str(protocol),
            "--output",
            str(tmp_path / "out"),
            "--research-id",
            "S-0007",
            "--note",
            "swing",
        ]
    )
    assert len(called) == 1
    [trial] = read_trials(gated / LEDGER_FILENAME)
    assert trial.window["end"] == "2025-04-30"


def test_swing_study_check_validates_without_recording_or_running(
    tmp_path, gated, monkeypatch, capsys
):
    called = []
    monkeypatch.setattr(
        "fwbg.portfolio.swing_study.run_swing_study", lambda *a: called.append(a)
    )
    protocol = swing_protocol(tmp_path, "2025-04-29")
    cli.main(
        [
            "swing-study",
            "--protocol",
            str(protocol),
            "--output",
            str(tmp_path / "out"),
            "--research-id",
            "S-0007",
            "--note",
            "preflight only",
            "--check",
        ]
    )
    assert "allowed; no trial recorded" in capsys.readouterr().out
    assert not called and read_trials(gated / LEDGER_FILENAME) == []


def test_run_check_uses_card_cutoff_without_recording(tmp_path, gated, capsys):
    config = write_run_inputs(tmp_path)
    cli.main(
        [
            "run",
            "--config",
            str(config),
            "--output",
            str(tmp_path / "out"),
            "--research-id",
            "S-0007",
            "--note",
            "preflight only",
            "--check",
        ]
    )
    assert "allowed; no trial recorded" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()
    assert read_trials(gated / LEDGER_FILENAME) == []


def write_select_inputs(tmp_path):
    """The run inputs in long format: two names, one signal each, prices past the cutoff."""
    dates = pd.bdate_range("2024-01-01", "2025-12-31")
    rows = [
        (date.date(), symbol, 100.0 + (i if symbol == "NA" else 0), 100.0, 1e9)
        for i, date in enumerate(dates)
        for symbol in ("NA", "B")
    ]
    columns = ["date", "symbol", "close_total_return", "close_raw", "dollar_volume"]
    pd.DataFrame(rows, columns=columns).to_csv(tmp_path / "prices.csv", index=False)
    (tmp_path / "signals.csv").write_text(
        "known_date,symbol,score\n2024-02-05,NA,2\n2024-02-05,B,1\n2025-11-03,B,9\n"
    )
    (tmp_path / "exits.csv").write_text("symbol,last_date,final_return\n")
    pd.DataFrame({"date": dates.date, "close_total_return": 100.0}).to_csv(
        tmp_path / "benchmark.csv", index=False
    )
    config = {
        "schema_version": 1,
        "name": "selection gate test",
        "base_currency": "USD",
        "prices": "prices.csv",
        "signals": "signals.csv",
        "exits": "exits.csv",
        "benchmark": "benchmark.csv",
        "rebalance": "monthly",
        "top_n": 1,
        "min_raw_price": 1,
        "min_dollar_volume": 0,
        "one_way_cost_bps": 5,
        "min_fee": 1,
        "max_volume_share": 0.01,
        "initial_capital": 10000,
        "missing_exit_return": -0.5,
        "random_draws": 3,
        "seed": 1,
        "max_signal_age_days": 3650,
        "max_gap_sessions": 5,
    }
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(config))
    return path


def select(path, output, *extra):
    cli.main(["select", "--config", str(path), "--output", str(output), *extra])


def test_select_is_refused_without_a_research_id(tmp_path, gated):
    path = write_select_inputs(tmp_path)
    with pytest.raises(SystemExit) as exc:
        select(path, tmp_path / "out", "--note", "x")
    assert exc.value.code == 2 and not (tmp_path / "out").exists()


def test_select_reads_only_data_before_the_cutoff_and_is_recorded(tmp_path, gated):
    path = write_select_inputs(tmp_path)
    select(path, tmp_path / "out", "--research-id", "S-0007", "--note", "first")
    equity = pd.read_csv(tmp_path / "out" / "equity.csv", index_col=0, parse_dates=True)
    assert equity.index.max() < pd.Timestamp(CUTOFF)
    trades = pd.read_csv(tmp_path / "out" / "trades.csv", keep_default_na=False)
    assert list(trades["symbol"]) == ["NA"]
    report = json.loads((tmp_path / "out" / "results.json").read_text())
    assert report["data_end_exclusive"] == CUTOFF and report["random"]["draws"] == 3
    [trial] = read_trials(gated / LEDGER_FILENAME)
    assert trial.kind is TrialKind.ITERATION and trial.metrics == {}
    with pytest.raises(SystemExit):
        select(path, tmp_path / "two", "--research-id", "S-0007", "--note", "again")


def test_renaming_a_select_config_does_not_make_it_new(tmp_path, gated):
    path = write_select_inputs(tmp_path)
    select(path, tmp_path / "out", "--research-id", "S-0007", "--note", "first")
    path.write_text(json.dumps({**json.loads(path.read_text()), "name": "renamed"}))
    with pytest.raises(SystemExit):
        select(path, tmp_path / "two", "--research-id", "S-0007", "--note", "again")
    assert len(read_trials(gated / LEDGER_FILENAME)) == 1


def test_select_ignores_benchmark_values_after_the_cutoff(tmp_path, gated):
    path = write_select_inputs(tmp_path)
    file = tmp_path / "benchmark.csv"
    file.write_text(file.read_text().replace("2025-12-31,100.0", "2025-12-31,broken"))
    select(path, tmp_path / "out", "--research-id", "S-0007", "--note", "first")
    assert (tmp_path / "out" / "results.json").exists()


def test_select_names_the_row_with_an_empty_date(tmp_path, gated, capsys):
    path = write_select_inputs(tmp_path)
    (tmp_path / "exits.csv").write_text("symbol,last_date,final_return\nNA,,0.1\n")
    with pytest.raises(SystemExit):
        select(path, tmp_path / "out", "--research-id", "S-0007", "--note", "first")
    assert "exits.csv line 2" in capsys.readouterr().err


def test_select_reports_a_total_loss(tmp_path, gated):
    path = write_select_inputs(tmp_path)
    prices = pd.read_csv(tmp_path / "prices.csv", keep_default_na=False)
    vanished = (prices["symbol"] == "NA") & (prices["date"] > "2024-06-03")
    prices[~vanished].to_csv(tmp_path / "prices.csv", index=False)
    (tmp_path / "signals.csv").write_text("known_date,symbol,score\n2024-02-05,NA,2\n")
    changes = {"missing_exit_return": -1, "one_way_cost_bps": 0, "min_fee": 0}
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))
    select(path, tmp_path / "out", "--research-id", "S-0007", "--note", "first")
    report = json.loads((tmp_path / "out" / "results.json").read_text())
    assert report["metrics"]["selection"]["total_return"] == -1
    assert report["against_benchmark"]["status"] == "total_loss"


def test_select_keeps_no_record_when_the_output_exists(tmp_path, gated):
    path = write_select_inputs(tmp_path)
    (tmp_path / "out").mkdir()
    with pytest.raises(SystemExit):
        select(path, tmp_path / "out", "--research-id", "S-0007", "--note", "first")
    assert not read_trials(gated / LEDGER_FILENAME)


LOOK = ("--research-id", "S-0007", "--note", "the look", "--holdout")


def test_select_holdout_trades_only_after_the_cutoff_and_counts_as_the_look(
    tmp_path, gated
):
    path = write_select_inputs(tmp_path)
    select(path, tmp_path / "out", *LOOK)
    equity = pd.read_csv(tmp_path / "out" / "equity.csv", index_col=0, parse_dates=True)
    # The cutoff is 30 April: that session decides, 1 May fills.
    assert equity.index[0] == pd.Timestamp("2025-04-30")
    assert equity.index[-1] == pd.Timestamp("2025-12-31")
    trades = pd.read_csv(tmp_path / "out" / "trades.csv", keep_default_na=False)
    assert trades["execution_date"].min() == "2025-05-01"
    assert set(trades["symbol"]) == {"NA", "B"}
    report = json.loads((tmp_path / "out" / "results.json").read_text())
    assert report["holdout_start"] == CUTOFF
    assert report["data_end_exclusive"] == "2026-01-01"
    [trial] = read_trials(gated / LEDGER_FILENAME)
    assert trial.kind is TrialKind.HOLDOUT and trial.metrics == {}
    assert trial.window["end"] == "2026-01-01"


def test_select_holdout_is_allowed_after_iterations_but_only_once(
    tmp_path, gated, capsys
):
    path = write_select_inputs(tmp_path)
    select(path, tmp_path / "dev", "--research-id", "S-0007", "--note", "first")
    select(path, tmp_path / "look", *LOOK)
    path.write_text(json.dumps({**json.loads(path.read_text()), "top_n": 2}))
    with pytest.raises(SystemExit) as exc:
        select(path, tmp_path / "again", *LOOK)
    assert exc.value.code == 2 and "holdout_repeat" in capsys.readouterr().err
    assert not (tmp_path / "again").exists()
    select(path, tmp_path / "reasoned", *LOOK, "--reason", "corrected input")
    kinds = [trial.kind for trial in read_trials(gated / LEDGER_FILENAME)]
    assert kinds == [TrialKind.ITERATION, TrialKind.HOLDOUT, TrialKind.HOLDOUT]


def keep_rows(tmp_path, name, column, last):
    frame = pd.read_csv(tmp_path / name, keep_default_na=False)
    frame[frame[column] <= last].to_csv(tmp_path / name, index=False)


@pytest.mark.parametrize(
    ("ends", "message"),
    [
        ({"prices.csv": CUTOFF, "benchmark.csv": CUTOFF}, "no eligible signal"),
        ({"prices.csv": "2025-05-01", "benchmark.csv": "2025-05-01"}, "two sessions"),
        ({"prices.csv": "2025-11-28"}, "benchmark runs past the last price"),
        ({"benchmark.csv": "2025-06-30"}, "missing from the benchmark calendar"),
    ],
)
def test_unusable_inputs_do_not_use_up_the_look(tmp_path, gated, capsys, ends, message):
    path = write_select_inputs(tmp_path)
    for name, last in ends.items():
        keep_rows(tmp_path, name, "date", last)
    with pytest.raises(SystemExit) as exc:
        select(path, tmp_path / "out", *LOOK)
    assert exc.value.code == 2 and message in capsys.readouterr().err
    assert not read_trials(gated / LEDGER_FILENAME)


def test_an_empty_date_does_not_use_up_the_look(tmp_path, gated, capsys):
    path = write_select_inputs(tmp_path)
    file = tmp_path / "benchmark.csv"
    file.write_text(file.read_text().replace("2025-12-31,", ","))
    with pytest.raises(SystemExit):
        select(path, tmp_path / "out", *LOOK)
    assert "benchmark.csv line" in capsys.readouterr().err
    assert not read_trials(gated / LEDGER_FILENAME)


def test_the_look_ends_with_the_calendar_whatever_the_date_format(tmp_path, gated):
    path = write_select_inputs(tmp_path)
    for name in ("prices.csv", "benchmark.csv"):
        file = tmp_path / name
        file.write_text(file.read_text().replace("2025-09-", "2025-9-"))
    select(path, tmp_path / "out", *LOOK)
    [trial] = read_trials(gated / LEDGER_FILENAME)
    assert trial.window["end"] == "2026-01-01"


def test_verdict_says_that_a_select_look_stored_no_metrics(tmp_path, gated):
    path = write_select_inputs(tmp_path)
    select(path, tmp_path / "out", *LOOK)
    [trial] = read_trials(gated / LEDGER_FILENAME)
    [line] = _holdout_lines(load_card(gated, "S-0007"), [trial])
    assert "no metrics in the register" in line and "criteria" not in line


def test_a_bad_config_does_not_use_up_the_holdout_look(tmp_path, gated):
    path = write_select_inputs(tmp_path)
    path.write_text(json.dumps({**json.loads(path.read_text()), "top_n": 0}))
    with pytest.raises(SystemExit):
        select(path, tmp_path / "out", *LOOK)
    assert not read_trials(gated / LEDGER_FILENAME)


def test_a_holdout_look_that_crashes_stays_counted(tmp_path, gated, monkeypatch):
    path = write_select_inputs(tmp_path)

    def crash(*_args, **_kwargs):
        raise ValueError("after the data was read")

    monkeypatch.setattr("fwbg.portfolio.selection_run.run_selection", crash)
    with pytest.raises(SystemExit):
        select(path, tmp_path / "out", *LOOK)
    [trial] = read_trials(gated / LEDGER_FILENAME)
    assert trial.kind is TrialKind.HOLDOUT


def test_holdout_without_the_register_is_refused(tmp_path, gated, monkeypatch):
    path = write_select_inputs(tmp_path)
    monkeypatch.setenv(GATE_ENV, "off")
    with pytest.raises(SystemExit) as exc:
        select(path, tmp_path / "out", *LOOK)
    assert exc.value.code == 2 and not (tmp_path / "out").exists()


def test_signals_that_end_before_the_cutoff_do_not_use_up_the_look(
    tmp_path, gated, capsys
):
    path = write_select_inputs(tmp_path)
    keep_rows(tmp_path, "signals.csv", "known_date", "2024-12-31")
    path.write_text(
        json.dumps({**json.loads(path.read_text()), "max_signal_age_days": 30})
    )
    with pytest.raises(SystemExit):
        select(path, tmp_path / "out", *LOOK)
    assert "no eligible signal" in capsys.readouterr().err
    assert not read_trials(gated / LEDGER_FILENAME)
