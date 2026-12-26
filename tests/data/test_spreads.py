"""Spread profile: measured per year and New York hour, stored beside the data file."""

import json
import os
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from fwbg.data import assets
from fwbg.data.spreads import (
    MIN_BARS_PER_HOUR,
    PROFILE_KEY,
    SpreadProfile,
    load_spread_profile,
    measure_spread_profile,
)

FALLBACK = 9.0


def _hours(start, days):
    return pd.date_range(start, periods=days * 24, freq="h")


def _profile():
    """10:00 New York costs 1, every other hour 4, in winter and in summer."""
    times = _hours("2024-01-02", 30).append(_hours("2024-07-01", 30))
    ny = times.tz_localize("UTC").tz_convert("America/New_York")
    return measure_spread_profile(times, np.where(ny.hour == 10, 1.0, 4.0))


def _write_report(csv_path, profile):
    csv_path.touch()
    path = csv_path.with_suffix(".quality.json")
    path.write_text(json.dumps({PROFILE_KEY: profile.to_dict()}))


def test_hours_follow_new_york_daylight_saving():
    times = pd.DatetimeIndex(
        ["2024-01-10 15:00", "2024-07-10 14:00", "2024-07-10 15:00"]
    )
    assert _profile().lookup(times, FALLBACK).tolist() == [1.0, 1.0, 4.0]


def test_time_zone_aware_times_are_converted():
    times = pd.DatetimeIndex(["2024-01-10 10:30"], tz="America/New_York")
    assert _profile().lookup(times, FALLBACK).tolist() == [1.0]


def test_years_are_measured_separately_and_unknown_years_use_the_fallback():
    times = _hours("2020-02-01", 30).append(_hours("2021-02-01", 30))
    profile = measure_spread_profile(times, np.where(times.year == 2020, 1.0, 3.0))
    asked = pd.DatetimeIndex(["2020-06-01", "2021-06-01", "2022-06-01"])
    assert profile.lookup(asked, FALLBACK).tolist() == [1.0, 3.0, FALLBACK]


def test_an_hour_with_few_bars_uses_the_years_median():
    times = _hours("2024-01-02", MIN_BARS_PER_HOUR)
    ny_hour = times.tz_localize("UTC").tz_convert("America/New_York").hour
    spreads = np.where(ny_hour == 3, 50.0, 2.0)
    spreads[np.flatnonzero(ny_hour == 3)[0]] = np.nan
    profile = measure_spread_profile(times, spreads)
    asked = pd.DatetimeIndex(["2024-05-01 07:00"])  # 03:00 New York
    assert profile.lookup(asked, FALLBACK).tolist() == [2.0]


def test_only_positive_finite_spreads_count():
    times = _hours("2024-01-02", 30)
    spreads = np.tile([2.0, 0.0, -1.0, np.nan], len(times) // 4)
    assert measure_spread_profile(times, spreads).all_hours == {2024: 2.0}
    assert measure_spread_profile(times, np.zeros(len(times))) is None


def test_profile_survives_json_and_scales():
    times = _hours("2024-01-02", 2)
    profile = SpreadProfile.from_dict(json.loads(json.dumps(_profile().to_dict())))
    expected = _profile().lookup(times, FALLBACK)
    assert profile.lookup(times, FALLBACK).tolist() == expected.tolist()
    assert (
        profile.scaled(2.0).lookup(times, FALLBACK).tolist() == (2 * expected).tolist()
    )


@pytest.mark.parametrize(
    "content",
    [
        "{broken",
        "[]",
        json.dumps({PROFILE_KEY: {"timezone": "UTC", "years": {}}}),
        json.dumps(
            {PROFILE_KEY: {"timezone": "America/New_York", "years": {"2024": {}}}}
        ),
        json.dumps(
            {
                PROFILE_KEY: {
                    "timezone": "America/New_York",
                    "years": {"2024": {"all": 1.0, "hours": [-1.0] * 24}},
                }
            }
        ),
    ],
)
def test_an_unusable_report_is_ignored_with_a_warning(tmp_path, caplog, content):
    (tmp_path / "X_HOUR_1.csv").touch()
    (tmp_path / "X_HOUR_1.quality.json").write_text(content)
    assert load_spread_profile(tmp_path / "X_HOUR_1.csv") is None
    assert "spread profile ignored" in caplog.text


def test_a_missing_report_or_profile_means_no_profile(tmp_path, caplog):
    csv_path = tmp_path / "X_HOUR_1.csv"
    csv_path.touch()
    assert load_spread_profile(csv_path) is None
    csv_path.with_suffix(".quality.json").write_text('{"spread_p90": 1.0}')
    assert load_spread_profile(csv_path) is None
    assert not caplog.text


def test_a_replaced_data_file_drops_the_old_profile(tmp_path, caplog):
    csv_path = tmp_path / "X_HOUR_1.csv"
    _write_report(csv_path, _profile())
    assert load_spread_profile(csv_path) is not None
    report_time = csv_path.with_suffix(".quality.json").stat().st_mtime
    os.utime(csv_path, (report_time + 5, report_time + 5))
    assert load_spread_profile(csv_path) is None
    assert "older than its data file" in caplog.text


def test_a_manual_spread_wins_over_the_profile(tmp_path, monkeypatch):
    csv_path = tmp_path / "X_HOUR_1.csv"
    _write_report(csv_path, _profile())
    asset = assets.AssetConfig("X", "INDEX", 0.1, FALLBACK, [])

    monkeypatch.setattr(
        assets, "load_asset_overrides", lambda: {"X": {"measured": 3.0}}
    )
    with_profile = assets.with_spread_profile(asset, csv_path)
    assert with_profile.spread_profile.all_hours == {2024: 4.0}
    assert replace(with_profile, spread_profile=None) == asset

    monkeypatch.setattr(assets, "load_asset_overrides", lambda: {"X": {"manual": 3.0}})
    assert assets.with_spread_profile(asset, csv_path) is asset


def test_download_stores_the_opening_spread_of_traded_bars(tmp_path, monkeypatch):
    dukascopy = pytest.importorskip("dukascopy_python")
    import fwbg.data.dukascopy as dk

    times = pd.date_range("2024-01-08", periods=24 * 5, freq="h", tz="UTC")
    volume = np.where(np.arange(len(times)) % 3 == 0, 0.0, 100.0)
    opening_gap = np.where(volume > 0, 0.02, 0.5)

    def fake_fetch(instrument, interval, side, start, end, on_frac):
        ask = side == dukascopy.OFFER_SIDE_ASK
        frame = pd.DataFrame(
            {"open": 1.1, "high": 2.0, "low": 1.0, "close": 1.1}, index=times
        )
        if ask:
            frame["open"] += opening_gap
            frame["high"] += 1.0
            frame["close"] += 0.1
        return frame.assign(volume=volume)

    monkeypatch.setattr(dk, "_fetch_with_progress", fake_fetch)
    monkeypatch.setattr(assets, "save_asset_spread", lambda *a, **k: None)
    result = dk.download(
        tmp_path,
        ["EURUSD"],
        "HOUR_1",
        times[0].to_pydatetime(),
        times[-1].to_pydatetime(),
    )[0]

    profile = load_spread_profile(tmp_path / result["file"])
    assert profile.all_hours == {2024: pytest.approx(0.02)}
