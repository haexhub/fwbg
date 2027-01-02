"""Check-only gate parity for descriptive analysis."""

import pandas as pd
import pytest

from fwbg.cli._analyze import run_analyze
from fwbg.research.ledger import LEDGER_FILENAME, read_trials
from fwbg.research.runs import GATE_ENV


@pytest.fixture
def gated(gate_register, monkeypatch):
    monkeypatch.setenv(GATE_ENV, "on")
    monkeypatch.setenv("FWBG_RESEARCH_DIR", str(gate_register))
    return gate_register


def test_signal_event_check_uses_registered_config_for_duplicate_gate(
    tmp_path, gated, capsys
):
    market = tmp_path / "EURUSD_HOUR.csv"
    pd.DataFrame(
        {
            "T": pd.date_range("2025-04-02", periods=3, freq="h"),
            "O": [100, 101, 102],
            "H": [102, 103, 104],
            "L": [99, 100, 101],
            "C": [101, 102, 103],
            "V": [1, 1, 1],
        }
    ).to_csv(market, index=False)
    signals = tmp_path / "events.csv"
    signals.write_text(
        "timestamp,direction\n2025-04-02T00:00:00Z,long\n", encoding="utf-8"
    )
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    data_link = tmp_path / "data-link"
    data_link.symlink_to(data_dir, target_is_directory=True)
    common = [
        str(market),
        "--signal-file",
        str(signals),
        "--event-horizon",
        "1",
        "--output-dir",
        str(tmp_path / "out"),
        "--data-path",
        str(data_link),
        "--research-id",
        "S-0007",
        "--note",
        "canonical timeframe gate check",
    ]
    run_analyze(common)

    with pytest.raises(SystemExit) as exc:
        run_analyze([*common, "--check"])
    assert exc.value.code == 2
    assert "duplicate_fingerprint" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        run_analyze([*common, "--check", "--reason", "same registered analysis"])
    assert exc.value.code == 0
    assert "Research gate: allowed (iteration)" in capsys.readouterr().out
    assert len(read_trials(gated / LEDGER_FILENAME)) == 1


@pytest.mark.parametrize("check", [False, True])
def test_unknown_timeframe_is_a_structured_gate_refusal(tmp_path, gated, check, capsys):
    market = tmp_path / "EURUSD_FOO.csv"
    market.write_text("T,O,H,L,C,V\n2025-04-02,100,102,99,101,1\n", encoding="utf-8")
    signals = tmp_path / "events.csv"
    signals.write_text(
        "timestamp,direction\n2025-04-02T00:00:00Z,long\n", encoding="utf-8"
    )
    args = [
        str(market),
        "--signal-file",
        str(signals),
        "--event-horizon",
        "1",
        "--output-dir",
        str(tmp_path / "out"),
        "--research-id",
        "S-0007",
        "--note",
        "reject unknown timeframe",
    ]
    if check:
        args.append("--check")

    with pytest.raises(SystemExit) as exc:
        run_analyze(args)

    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "invalid_config" in error
    assert "FOO" in error
    assert read_trials(gated / LEDGER_FILENAME) == []
