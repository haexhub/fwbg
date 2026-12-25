"""Dukascopy historical-data downloader → fwbg CSV (``T,O,H,L,C,V``).

Wraps `dukascopy-python` (which handles the instrument catalogue, per-instrument
price scaling and the compressed ``.bi5`` tick decoding) and writes ready-to-
backtest CSVs straight into a CSV source's datasource directory — so a download
needs no manual ETL/``prepare`` step afterwards.

Output matches ``CSVSourceConfig.prepare``: columns ``T,O,H,L,C,V`` with
``T`` formatted ``%Y-%m-%d %H:%M:%S`` (UTC) and ``V`` falling back to 0.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import dukascopy_python as dk
import dukascopy_python.instruments as dk_instruments

from fwbg.data.atomic import write_csv_atomic, write_text_atomic

log = logging.getLogger(__name__)


# dukascopy_python issues bare ``requests.get`` calls with no timeout, so a
# stalled Dukascopy connection blocks the reading thread forever instead of
# raising. Its own ``_stream`` loop already retries on exceptions — it just
# never sees one on a silently hung socket. Inject a default timeout into the
# library's requests so a stall raises, is retried, and ultimately surfaces as
# a DukascopyError instead of hanging the whole download (and any run waiting on
# the data). (connect, read) seconds; overridable via env for slow links.
_HTTP_TIMEOUT = (
    float(os.getenv("FWBG_DUKASCOPY_CONNECT_TIMEOUT", "10")),
    float(os.getenv("FWBG_DUKASCOPY_READ_TIMEOUT", "60")),
)


class _TimeoutRequests:
    """Proxy for the ``requests`` module that supplies a default ``timeout`` to
    the library's bare ``requests.get`` calls; everything else delegates through."""

    def __init__(self, real, timeout):
        self._real = real
        self._timeout = timeout

    def get(self, *args, **kwargs):
        kwargs.setdefault("timeout", self._timeout)
        return self._real.get(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._real, name)


dk.requests = _TimeoutRequests(dk.requests, _HTTP_TIMEOUT)


class DukascopyError(RuntimeError):
    """Raised for unsupported timeframes/instruments or download failures."""


# Friendly timeframe key -> (dukascopy interval const, fwbg filename label).
TIMEFRAMES: dict[str, tuple[str, str]] = {
    "MINUTE_1": (dk.INTERVAL_MIN_1, "MINUTE_1"),
    "MINUTE_5": (dk.INTERVAL_MIN_5, "MINUTE_5"),
    "MINUTE_15": (dk.INTERVAL_MIN_15, "MINUTE_15"),
    "MINUTE_30": (dk.INTERVAL_MIN_30, "MINUTE_30"),
    "HOUR_1": (dk.INTERVAL_HOUR_1, "HOUR_1"),
    "HOUR_4": (dk.INTERVAL_HOUR_4, "HOUR_4"),
    "DAY_1": (dk.INTERVAL_DAY_1, "DAY_1"),
}


def _normalize(symbol: str) -> str:
    return (
        symbol.replace("/", "")
        .replace("_", "")
        .replace("-", "")
        .replace(".", "")
        .upper()
    )


def _build_instrument_index() -> dict[str, str]:
    """Map normalized symbol (e.g. ``EURUSD``) -> dukascopy id (e.g. ``EUR/USD``)."""
    index: dict[str, str] = {}
    for name in dir(dk_instruments):
        if not name.startswith("INSTRUMENT_"):
            continue
        value = getattr(dk_instruments, name)
        if isinstance(value, str):
            index.setdefault(_normalize(value), value)
    return index


_INSTRUMENTS = _build_instrument_index()


# fwbg canonical asset names (data/assets.py, IG-broker style) -> dukascopy
# instrument ids. dukascopy-python only names the index majors via legacy
# ``E_*`` constants (``E_SandP-500``, …) that are absent from the bundled
# history metadata, so without this map neither the fwbg name nor the real
# dukascopy id would resolve. Keys are pre-normalized (no separators).
_ALIASES: dict[str, str] = {
    "SPX500": "USA500.IDX/USD",
    "NAS100": "USATECH.IDX/USD",
    "DOW30": "USA30.IDX/USD",
    "DAX": "DEU.IDX/EUR",
    "FTSE100": "GBR.IDX/GBP",
    "EU50": "EUS.IDX/EUR",
    "CAC40": "FRA.IDX/EUR",
    "JP225": "JPN.IDX/JPY",
    "ASX200": "AUS.IDX/AUD",
    "HK50": "HKG.IDX/HKD",
    "GOLD": "XAU/USD",
    "SILVER": "XAG/USD",
    "BRENT": "BRENT.CMD/USD",
}


def _derive_instrument_id(meta_key: str) -> str:
    """dukascopy-node metadata keys are ``<base><quote>`` with a 3-letter quote
    currency (``USA500.IDXUSD``, ``AAPL.USUSD``, ``EURUSD``); the fetchable
    instrument id re-inserts the slash: ``USA500.IDX/USD``."""
    return f"{meta_key[:-3]}/{meta_key[-3:]}"


# Asset-class label derived from the ``INSTRUMENT_<GROUP>_…`` constant-name prefix.
# Anything not listed here (country prefixes like US/UK/GERMANY/…) is a single stock.
_GROUP_LABELS: dict[str, str] = {
    "FX": "Forex",
    "VCCY": "Krypto",
    "CMD": "Rohstoffe",
    "IDX": "Indizes",
    "ETF": "ETF",
    "BND": "Anleihen",
}

# Per-instrument history metadata bundled from the dukascopy-node catalogue:
# normalized symbol -> {description, minute, hourly, daily} (history-start dates).
_META_PATH = Path(__file__).with_name("dukascopy_meta.json")


def _build_group_index() -> dict[str, str]:
    """Map normalized symbol -> friendly asset-class label (e.g. ``Forex``)."""
    groups: dict[str, str] = {}
    for name in dir(dk_instruments):
        if not name.startswith("INSTRUMENT_"):
            continue
        value = getattr(dk_instruments, name)
        if not isinstance(value, str):
            continue
        parts = name.split("_")
        prefix = parts[1] if len(parts) > 1 else ""
        groups.setdefault(_normalize(value), _GROUP_LABELS.get(prefix, "Aktien"))
    return groups


@lru_cache(maxsize=1)
def _meta_instruments() -> dict[str, tuple[str, dict]]:
    """Normalized symbol -> (instrument id, history metadata) for every entry
    of the bundled dukascopy-node catalogue. The id comes from the installed
    library's constant where one exists and is derived from the metadata key
    otherwise — ``dk.fetch`` takes the id as a plain string, so instruments the
    library doesn't name (notably the index majors like ``USA500.IDX/USD``)
    are still fetchable."""
    meta: dict = json.loads(_META_PATH.read_text())
    out: dict[str, tuple[str, dict]] = {}
    for raw_key, m in meta.items():
        norm = _normalize(raw_key)
        out[norm] = (_INSTRUMENTS.get(norm) or _derive_instrument_id(raw_key), m)
    return out


@lru_cache(maxsize=1)
def instrument_catalogue() -> list[dict]:
    """Downloadable instruments joined with their per-timeframe history starts.

    Returns every instrument of the bundled history metadata (the
    dukascopy-node catalogue), so the UI never offers something whose available
    range is unknown. Each entry::

        {
          "symbol": "EURUSD",            # ready to pass straight to download()
          "id": "EUR/USD",
          "description": "Euro vs US Dollar",
          "group": "Forex",
          "historyStart": {"minute": "2003-05-04", "hourly": "2003-05-04",
                           "daily": "1973-03-01"},
        }

    The three ``historyStart`` granularities map onto our timeframes: minute
    candles (MINUTE_*), hourly candles (HOUR_*) and daily candles (DAY_1).
    """
    groups = _build_group_index()
    out: list[dict] = []
    for norm_key, (instrument_id, m) in _meta_instruments().items():
        group = groups.get(norm_key)
        if group is None:
            # Metadata-only instrument (no library constant): label from the id.
            if ".IDX" in instrument_id:
                group = "Indizes"
            elif ".CMD" in instrument_id:
                group = "Rohstoffe"
            else:
                group = "Aktien"
        out.append(
            {
                "symbol": norm_key,
                "id": instrument_id,
                "description": m.get("description") or instrument_id,
                "group": group,
                "historyStart": {
                    "minute": m.get("minute"),
                    "hourly": m.get("hourly"),
                    "daily": m.get("daily"),
                },
            }
        )
    out.sort(key=lambda r: (r["group"], r["description"]))
    return out


def available_timeframes() -> list[str]:
    return list(TIMEFRAMES.keys())


def resolve_instrument(symbol: str) -> str:
    """Resolve a user symbol to a dukascopy instrument id. Accepts fwbg
    canonical asset names (``SPX500``), ``EURUSD``, ``EUR/USD``, ``EUR_USD``
    or the raw dukascopy id."""
    key = _normalize(symbol)
    alias = _ALIASES.get(key)
    if alias is not None:
        return alias
    if key in _INSTRUMENTS:
        return _INSTRUMENTS[key]
    hit = _meta_instruments().get(key)
    if hit is not None:
        return hit[0]
    raise DukascopyError(f"unknown Dukascopy instrument: {symbol!r}")


def _fetch_with_progress(instrument, interval, side, start, end, on_frac):
    """Like ``dk.fetch`` but reports progress in [0, 1] via *on_frac* as bars stream
    in (estimated from how far the latest bar's timestamp has advanced through the
    requested range). Falls back to a plain ``dk.fetch`` (single 0→1 step) if the
    library's internal streaming helpers are unavailable or change.
    """
    import pandas as pd

    stream = getattr(dk, "_stream", None)
    interval_units = getattr(dk, "_interval_units", None)
    cols_for_unit = getattr(dk, "_get_dataframe_columns_for_timeunit", None)
    if stream is None or interval_units is None or cols_for_unit is None:
        df = dk.fetch(instrument, interval, side, start, end)
        on_frac(1.0)
        return df

    start_ms = start.timestamp() * 1000
    span_ms = max(end.timestamp() * 1000 - start_ms, 1.0)
    try:
        columns = cols_for_unit(interval_units[interval])
        rows = []
        last = -1.0
        for row in stream(
            instrument=instrument,
            interval=interval,
            offer_side=side,
            start=start,
            end=end,
            max_retries=7,
            limit=30_000,
        ):
            rows.append(row)
            frac = (row[0] - start_ms) / span_ms
            if frac - last >= 0.01:
                last = frac
                on_frac(min(max(frac, 0.0), 1.0))
        df = pd.DataFrame(data=rows, columns=columns)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df.set_index("timestamp")
        on_frac(1.0)
        return df
    except Exception:  # noqa: BLE001 — degrade gracefully if lib internals change
        log.warning(
            "dukascopy: streaming progress failed, using plain fetch", exc_info=True
        )
        df = dk.fetch(instrument, interval, side, start, end)
        on_frac(1.0)
        return df


def _previous_long_holes(report_path: Path) -> list[list[str]]:
    """Long holes the last download recorded, read before its report is replaced."""
    try:
        holes = json.loads(report_path.read_text()).get("long_holes", [])
    except (OSError, ValueError, AttributeError):
        return []
    return holes if isinstance(holes, list) else []


def download(
    out_dir: Path | str,
    symbols: list[str],
    timeframe: str,
    start: datetime,
    end: datetime,
    offer_side: str = "bid",  # deprecated/ignored: OHLC is now mid = (bid+ask)/2
    manual_spread: float | None = None,
    progress_cb=None,
) -> list[dict]:
    """Download bid+ask bars per symbol, write mid-priced ``{SYMBOL}_{TF}.csv``
    and record a conservative bid-ask spread for backtesting.

    The written OHLC is the unbiased mid price ``(bid+ask)/2``. The spread is
    measured as the **90th percentile** of the per-bar ``ask_close - bid_close``
    gap (a single fixed value that already leans pessimistic, so brief spread
    spikes are roughly covered) and persisted per symbol via
    :func:`fwbg.data.assets.save_asset_spread`. If ``manual_spread`` is given it is
    stored as a user override that wins over the measured value in backtests.
    The median spread per year and hour goes into the ``.quality.json`` beside the
    file (:mod:`fwbg.data.spreads`); backtests charge it instead of the fixed value.
    ``offer_side`` is accepted for backwards compatibility but ignored.

    Returns one result dict per symbol: ``{symbol, file, rows, spread[, warning]}``.
    """
    import pandas as pd

    from fwbg.data.assets import save_asset_spread
    from fwbg.data.quality import assess_bars, confirmed_holes
    from fwbg.data.spreads import PROFILE_KEY, opening_spread_profile, percentile_spread

    if timeframe not in TIMEFRAMES:
        raise DukascopyError(
            f"unsupported timeframe {timeframe!r}; choose from {available_timeframes()}"
        )
    interval, tf_label = TIMEFRAMES[timeframe]

    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    if end <= start:
        raise DukascopyError("end must be after start")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    total = len(symbols)
    results: list[dict] = []
    for i, raw_symbol in enumerate(symbols):
        instrument = resolve_instrument(raw_symbol)
        clean = _normalize(raw_symbol)
        filename = f"{clean}_{tf_label}.csv"
        dest = out_path / filename

        def report(local: float, phase: str):
            if progress_cb is None:
                return
            overall = (i + min(max(local, 0.0), 1.0)) / total if total else 1.0
            progress_cb(
                {
                    "percent": round(overall * 100, 1),
                    "symbol": clean,
                    "phase": phase,
                    "symbol_index": i + 1,
                    "symbol_total": total,
                }
            )

        log.info(
            "dukascopy: fetching %s %s %s..%s (bid+ask)",
            instrument,
            timeframe,
            start,
            end,
        )
        # bid ≈ first 45% of this symbol, ask the next 45%, write/spread the last 10%.
        report(0.0, "bid")
        bid = _fetch_with_progress(
            instrument,
            interval,
            dk.OFFER_SIDE_BID,
            start,
            end,
            lambda f: report(0.45 * f, "bid"),
        )
        report(0.45, "ask")
        ask = _fetch_with_progress(
            instrument,
            interval,
            dk.OFFER_SIDE_ASK,
            start,
            end,
            lambda f: report(0.45 + 0.45 * f, "ask"),
        )
        report(0.9, "write")

        if bid is None or bid.empty or ask is None or ask.empty:
            results.append(
                {
                    "symbol": clean,
                    "file": filename,
                    "rows": 0,
                    "warning": "no data in range",
                }
            )
            continue

        # Align both sides on their common timestamps before combining.
        bid, ask = bid.align(ask, join="inner", axis=0)
        if bid.empty:
            results.append(
                {
                    "symbol": clean,
                    "file": filename,
                    "rows": 0,
                    "warning": "no overlapping bid/ask bars",
                }
            )
            continue

        ts = pd.DatetimeIndex(bid.index)
        ts = ts.tz_convert("UTC") if ts.tz is not None else ts.tz_localize("UTC")

        mid = {
            c: (bid[c].to_numpy() + ask[c].to_numpy()) / 2.0
            for c in ("open", "high", "low", "close")
        }
        if "volume" in bid.columns and "volume" in ask.columns:
            volume = (bid["volume"].to_numpy() + ask["volume"].to_numpy()) / 2.0
        else:
            volume = 0

        out = pd.DataFrame(
            {
                "T": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "O": mid["open"],
                "H": mid["high"],
                "L": mid["low"],
                "C": mid["close"],
                "V": volume,
            }
        )
        write_csv_atomic(out, dest, index=False)

        spread = percentile_spread(bid, ask)
        if spread > 0:
            save_asset_spread(clean, spread, manual=False)
        if manual_spread and manual_spread > 0:
            save_asset_spread(clean, float(manual_spread), manual=True)

        quality_df = pd.DataFrame(
            {
                "O": mid["open"],
                "H": mid["high"],
                "L": mid["low"],
                "C": mid["close"],
                "V": volume,
            },
            index=ts,
        )
        report = assess_bars(
            quality_df, timeframe=timeframe, requested_start=start, requested_end=end
        )
        report["spread_p90"] = spread
        report[PROFILE_KEY] = opening_spread_profile(ts, bid, ask)
        report_path = dest.with_suffix(".quality.json")
        # A long hole the previous download had as well is the source's, not a
        # failed download: data ensure stops fetching the file again for it.
        report["confirmed_holes"] = confirmed_holes(
            report["long_holes"], _previous_long_holes(report_path)
        )
        write_text_atomic(report_path, json.dumps(report, indent=2))
        for warning in report["warnings"]:
            log.warning("dukascopy: %s: %s", clean, warning)

        log.info(
            "dukascopy: wrote %s (%d bars, spread_p90=%.6g)", dest, len(out), spread
        )
        result = {
            "symbol": clean,
            "file": filename,
            "rows": int(len(out)),
            "spread": spread,
            "quality": {
                "warnings": report["warnings"],
                "coverage": report["coverage"],
                "n_gaps": report["n_gaps"],
            },
        }
        if manual_spread and manual_spread > 0:
            result["manual_spread"] = float(manual_spread)
        results.append(result)

    return results
