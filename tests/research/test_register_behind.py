"""Registering a card needs the cards that other computers already pushed."""

import shlex
import subprocess
from datetime import date

import pytest

from fwbg.research.card import load_card
from fwbg.research.commands import CommandError, new_card

TODAY = date(2026, 10, 20)


def git(cwd, *args) -> str:
    result = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


@pytest.fixture
def shared_register(gate_register, tmp_path):
    """The gate register with an ``origin``, and a second clone on another computer."""
    origin, other = tmp_path / "origin.git", tmp_path / "other computer"
    git(tmp_path, "clone", "--quiet", "--bare", str(gate_register), str(origin))
    git(gate_register, "remote", "add", "origin", str(origin))
    git(tmp_path, "clone", "--quiet", str(origin), str(other))
    return gate_register, other


def test_new_card_refuses_a_register_behind_its_remote(shared_register):
    register, other = shared_register
    new_card(other, "Elsewhere", [], TODAY)
    git(other, "push", "--quiet", "origin", "main")
    before = git(register, "rev-parse", "HEAD")
    with pytest.raises(CommandError, match="behind origin/main.*pull origin main"):
        new_card(register, "Here", [], TODAY)
    assert load_card(register, "S-0008") is None
    assert git(register, "rev-parse", "HEAD") == before
    git(register, "pull", "--quiet", "origin", "main")
    assert new_card(register, "Here", [], TODAY).name == "S-0009-here.md"


def test_new_card_refuses_when_the_missing_commits_are_already_fetched(shared_register):
    register, other = shared_register
    new_card(other, "Elsewhere", [], TODAY)
    git(other, "push", "--quiet", "origin", "main")
    git(register, "fetch", "--quiet", "origin")
    with pytest.raises(CommandError, match="behind origin/main"):
        new_card(register, "Here", [], TODAY)


def test_new_card_accepts_unpushed_cards_of_its_own(shared_register):
    register, _ = shared_register
    new_card(register, "First", [], TODAY)
    assert new_card(register, "Second", [], TODAY).name == "S-0009-second.md"


def test_new_card_warns_when_the_remote_is_unreachable(gate_register, tmp_path, caplog):
    git(gate_register, "remote", "add", "origin", str(tmp_path / "missing.git"))
    assert new_card(gate_register, "Offline", [], TODAY).name == "S-0008-offline.md"
    assert "could not compare the research register with origin/main" in caplog.text


def test_new_card_accepts_an_empty_remote(gate_register, tmp_path, caplog):
    git(tmp_path, "init", "--quiet", "--bare", "empty.git")
    git(gate_register, "remote", "add", "origin", str(tmp_path / "empty.git"))
    assert (
        new_card(gate_register, "First push", [], TODAY).name == "S-0008-first-push.md"
    )
    assert caplog.text == ""


def test_the_pull_command_in_the_refusal_works_for_a_path_with_spaces(shared_register):
    register, other = shared_register
    new_card(register, "Elsewhere", [], TODAY)
    git(register, "push", "--quiet", "origin", "main")
    with pytest.raises(CommandError) as refused:
        new_card(other, "Here", [], TODAY)
    subprocess.run(
        shlex.split(str(refused.value).partition("first run: ")[2]), check=True
    )
    assert new_card(other, "Here", [], TODAY).name == "S-0009-here.md"
