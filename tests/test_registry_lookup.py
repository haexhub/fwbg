"""A plugin loaded on its own must not hide the plugins still to be discovered."""

import pytest

from fwbg.core import registry as core_registry


@pytest.mark.parametrize(
    ("getter", "registry"),
    [
        ("get_exit_strategy", "EXIT_STRATEGY_REGISTRY"),
        ("get_exit_modifier", "EXIT_MODIFIER_REGISTRY"),
        ("get_entry_modifier", "ENTRY_MODIFIER_REGISTRY"),
        ("get_preprocessor", "PREPROCESSOR_REGISTRY"),
        ("get_risk_manager", "RISK_MANAGER_REGISTRY"),
    ],
)
def test_getter_discovers_a_name_missing_from_a_filled_registry(
    monkeypatch, getter, registry
):
    plugins = {"loaded_alone": object}
    monkeypatch.setattr(core_registry, registry, plugins)
    monkeypatch.setattr(
        core_registry,
        "_ensure_plugins_loaded",
        lambda: plugins.update(discovered=int),
    )
    assert getattr(core_registry, getter)("discovered") is int
