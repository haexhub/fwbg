"""
Daten laden und Makro-Indikatoren integrieren
"""

import logging
import os
import pandas as pd
import numpy as np

from .macro_contract import RELEASE_COL, merge_respect_release
from .resample import TIMEFRAME_ATTR, parse_symbol_timeframe

log = logging.getLogger(__name__)


def _has_header(path):
    """Prüft, ob die CSV-Datei einen Header hat."""
    with open(path, "r") as f:
        first_line = f.readline().strip()
        if not first_line:
            return True  # Leere Datei - pandas default
        first_col = first_line.split(",")[0]
        # Ein Header hat typischerweise Text wie "Time", "Date", "Open" etc.
        # Kein Header hat Datum wie "2024-01-01" oder Zahl
        # Datum erkennen: enthält "-" und besteht aus digits/hyphens
        is_date = "-" in first_col and all(c in "0123456789- :" for c in first_col)
        if is_date:
            return False
        try:
            # Epoch seconds or milliseconds, not a row number.
            return not (float(first_col.strip('"')) > 1e9)
        except ValueError:
            return True


def _validate_ohlc(df, path):
    """Validate OHLC data after loading."""
    sym = os.path.basename(path).split("_")[0]
    ohlc = ["O", "H", "L", "C"]
    present = [c for c in ohlc if c in df.columns]

    # Check OHLC columns are numeric
    for col in present:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(
                f"{sym}: Column '{col}' is not numeric (dtype={df[col].dtype})"
            )

    if present:
        # Check for inf values
        numeric_df = df[present]
        inf_counts = np.isinf(numeric_df).sum()
        has_inf = inf_counts[inf_counts > 0]
        if len(has_inf) > 0:
            raise ValueError(f"{sym}: OHLC contains inf values: {has_inf.to_dict()}")

        # Check for non-positive prices
        min_vals = numeric_df.min()
        non_positive = min_vals[min_vals <= 0]
        if len(non_positive) > 0:
            raise ValueError(
                f"{sym}: OHLC contains non-positive values: {non_positive.to_dict()}"
            )


def _parse_timestamp_col(series):
    """Parst eine Timestamp-Spalte flexibel.

    Unterstützt:
    - ISO-Datetime-Strings ("2024-01-01 09:00:00")
    - Unix-Millisekunden (z.B. 1388534400000 — > 1e12)
    - Unix-Sekunden (z.B. 1388534400 — > 1e9)
    - Strings mit UTC-Offset ("2024-07-01 10:00:00+02:00"), auch gemischt
    """
    sample = series.iloc[0]
    try:
        val = float(sample)
        if val > 1e12:
            return pd.to_datetime(pd.to_numeric(series), unit="ms")
        if val > 1e9:
            return pd.to_datetime(pd.to_numeric(series), unit="s")
    except (ValueError, TypeError):
        pass
    try:
        return pd.to_datetime(series)
    except ValueError as exc:
        if "Mixed timezones" not in str(exc):
            raise
        # Offsets that differ within one column (a DST change): one common zone.
        return pd.to_datetime(series, utc=True)


def apply_date_window(
    df: pd.DataFrame, start_date: str | None, end_date: str | None
) -> pd.DataFrame:
    """Restrict `df` (DatetimeIndex) to a half-open date window [start_date, end_date).

    `start_date` is inclusive, `end_date` is exclusive — this keeps in-sample
    and holdout windows that share a boundary date from overlapping. Either
    bound may be omitted. Raises `ValueError` naming the bad value if a date
    string cannot be parsed.
    """
    start = None
    end = None
    if start_date is not None:
        try:
            start = pd.Timestamp(start_date)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid start_date {start_date!r}: {exc}") from exc
    if end_date is not None:
        try:
            end = pd.Timestamp(end_date)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid end_date {end_date!r}: {exc}") from exc

    if start is not None and end is not None:
        return df.loc[(df.index >= start) & (df.index < end)]
    if start is not None:
        return df.loc[df.index >= start]
    if end is None:
        return df
    return df.loc[df.index < end]


def load_data_aligned(
    path: str,
    *,
    require_ohlc: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame | None:
    """Lädt OHLC-Daten aus CSV; der Index ist naive UTC.

    require_ohlc disables the close-only fallback and checks header order.
    Returns None only for a missing or empty file; unreadable or invalid data
    (parse errors, non-numeric or non-positive OHLC) raises.
    """
    try:
        # Prüfe ob Header vorhanden
        has_header = _has_header(path)
        windowed = bool(start_date or end_date)
        # Keep out-of-window prices from influencing numeric type inference.
        df_raw = pd.read_csv(
            path, header=0 if has_header else None, dtype=str if windowed else None
        )
        if df_raw.empty:
            log.warning("load_data_aligned: %s has no data rows", path)
            return None

        # Bestimme Start-Offset der Datenspalten.
        # Mit Header: start=0 (erste Spalte ist Timestamp).
        #   AUSNAHME: wenn erste Spalte ein fortlaufender Zeilenindex ist (0,1,2,...).
        #   Heuristik: Wert ist numerisch und < 1e6 (kein Unix-Timestamp).
        # Ohne Header: start=0 (erste Spalte ist immer Datum/Timestamp).
        start = 0
        if has_header:
            try:
                first_val = float(df_raw.iloc[0, 0])
                # Zeilenindex ist typisch < 1.000.000; Unix-Sekunden > 1e9
                start = 1 if first_val < 1e6 else 0
            except (ValueError, TypeError):
                start = 0

        if require_ohlc:
            prices = df_raw.columns[start + 1 : start + 5]
            expected = ("open", "high", "low", "close")
            if len(prices) != 4 or (
                has_header
                and any(
                    str(label).strip().lower() not in (name, name[0])
                    for label, name in zip(prices, expected)
                )
            ):
                raise ValueError(
                    "event analysis requires observed OHLC columns in order"
                )

        if len(df_raw.columns) >= start + 6:
            # 6 Spalten: T, O, H, L, C, V
            df = df_raw.iloc[
                :, [start, start + 1, start + 2, start + 3, start + 4, start + 5]
            ].copy()
            df.columns = ["T", "O", "H", "L", "C", "V"]
        elif len(df_raw.columns) >= start + 5:
            # 5 Spalten: T, O, H, L, C (kein Volume)
            df = df_raw.iloc[
                :, [start, start + 1, start + 2, start + 3, start + 4]
            ].copy()
            df.columns = ["T", "O", "H", "L", "C"]
            df["V"] = 0  # Dummy Volume
        else:
            df = df_raw.iloc[:, [start, start + 1]].copy()
            df.columns = ["T", "C"]
            df["O"] = df["H"] = df["L"] = df["C"]
        df["T"] = _parse_timestamp_col(df["T"])
        # Timestamp convention (see fwbg.core.data_sources): naive timestamps are
        # UTC and stay as they are, which also avoids DST problems (ambiguous /
        # nonexistent local times). Values that carry a UTC offset are converted
        # to UTC first, so the naive index is never local wall-clock time.
        if df["T"].dt.tz is not None:
            df["T"] = df["T"].dt.tz_convert("UTC").dt.tz_localize(None)
        df = df.set_index("T")

        if windowed:
            df = apply_date_window(df, start_date, end_date).copy()
            for column in df.columns:
                df[column] = pd.to_numeric(
                    df[column], errors="coerce" if column == "V" else "raise"
                )

        # Validate OHLC data
        _validate_ohlc(df, path)
        parsed = parse_symbol_timeframe(os.path.splitext(os.path.basename(path))[0])
        if parsed is not None:
            df.attrs[TIMEFRAME_ATTR] = parsed[1]

        return df
    except (FileNotFoundError, pd.errors.EmptyDataError) as exc:
        # Absent or empty file: "no data" for this symbol. Anything else (parse
        # errors, invalid OHLC) propagates so it is not mistaken for missing data.
        log.warning("load_data_aligned: no data in %s: %s", path, exc)
        return None


def load_macro_csv(path):
    """
    Lädt eine Makro-CSV-Datei mit flexibler Spalten-Erkennung.
    Unterstützt: DATE, Datetime, Time als Index-Spalte.
    """
    if not os.path.exists(path):
        return None

    try:
        raw_df = pd.read_csv(path, nrows=1)
        cols = list(raw_df.columns)

        # Finde Datums-Spalte (case-insensitive)
        date_col = None
        for candidate in ["DATE", "Datetime", "datetime", "Time", "time", "Date"]:
            if candidate in cols:
                date_col = candidate
                break

        if not date_col:
            return None

        macro_df = pd.read_csv(path, parse_dates=[date_col], index_col=date_col)
        return macro_df
    except Exception:
        return None


# ============================================================================
# Generic Data Loading Orchestrator
# ============================================================================


def run_data_loading(df, data_loading_configs):
    """
    Generic data-loading orchestrator.

    For each config:
    1. Resolve DataSource (source → CSV/REST/DB)
    2. Call source.load(items) → LoadResult
    3. Align raw data to DataFrame index (Daily→Intraday, Forward-Fill)
    4. Add base columns to DataFrame
    5. Call DATA_LOADING plugin → Computation
    """
    import logging
    from fwbg.core.data_sources import get_data_source, discover_sources, _DATA_SOURCES
    from fwbg.core.registry import get_data_loader

    if not _DATA_SOURCES:
        discover_sources()
    from fwbg_sdk import PipelineContext

    log = logging.getLogger(__name__)

    if not data_loading_configs:
        return df

    for cfg in data_loading_configs:
        source_name = cfg.get("source")
        plugin_name = cfg.get("name")
        params = cfg.get("params", {})
        items = params.get("indicators", {})

        # No indicators specified → use plugin defaults
        if not items and plugin_name:
            try:
                cls = get_data_loader(plugin_name)
            except ValueError:
                pass
            else:
                defaults = cls.get_default_params()
                items = defaults.get("indicators", {})
                params["indicators"] = items

        # 1. Load raw data from DataSource
        if source_name and items:
            source = get_data_source(source_name)
            result = source.load(items)

            # 2. Align daily data to intraday index via forward-fill
            # IMPORTANT: Use PREVIOUS day's close to prevent lookahead bias.
            # On day D, the daily close is only available after market close,
            # so intraday bars on day D must use day D-1's value.
            date_series = df.index.date
            prev_date = pd.Series(date_series, index=df.index).map(
                lambda d: pd.Timestamp(d) - pd.Timedelta(days=1)
            )

            for prefix, raw_df in result.data.items():
                if "Close" not in raw_df.columns:
                    continue
                macro_col = f"macro_{prefix}"

                if RELEASE_COL in raw_df.columns:
                    # Source declares a release calendar (e.g. COT) — asof-join
                    # on release_date so bars before publication see NaN.
                    macro_df = raw_df.reset_index()[[RELEASE_COL, "Close"]].rename(
                        columns={"Close": macro_col}
                    )
                    macro_df[RELEASE_COL] = pd.to_datetime(macro_df[RELEASE_COL])
                    # Normalise tz so a tz-naive bar index can compare against
                    # a tz-aware release_date (CSV round-trips often produce
                    # UTC tz-aware columns).  Bars in this codebase are stored
                    # tz-naive; we keep that domain.
                    if df.index.tz is None and macro_df[RELEASE_COL].dt.tz is not None:
                        macro_df[RELEASE_COL] = (
                            macro_df[RELEASE_COL]
                            .dt.tz_convert("UTC")
                            .dt.tz_localize(None)
                        )
                    df = merge_respect_release(df, macro_df, prefix, [macro_col])
                else:
                    # Legacy 1-calendar-day shift for daily series without a
                    # release calendar.  See docs/data/macro-release-dates.md
                    # for the known limitations of this path.
                    # Key by calendar date: a daily series stamped with a time
                    # of day or a timezone would otherwise match no bar date.
                    # A bar sees the last close dated on or before the previous
                    # calendar day (as of), so Monday bars see Friday's close
                    # and a missing day falls back to the close before it.
                    days = pd.DatetimeIndex(raw_df.index)
                    if days.tz is not None:
                        days = days.tz_localize(None)
                    closes = pd.Series(
                        raw_df["Close"].to_numpy(dtype=float), index=days.normalize()
                    )
                    closes = closes[closes.index.notna()].dropna()
                    closes = closes[~closes.index.duplicated(keep="last")].sort_index()
                    df[macro_col] = (
                        closes.asof(pd.DatetimeIndex(prev_date.to_numpy())).to_numpy()
                        if len(closes)
                        else np.nan
                    )

            log.debug(f"Loaded {len(result.data)} items from source '{source_name}'")

        # 3. Run computation plugin
        if plugin_name:
            try:
                cls = get_data_loader(plugin_name)
            except ValueError as exc:
                # A configured loader that cannot be resolved must not be dropped
                # silently: the strategy would run without the features it asks for.
                raise ValueError(
                    f"DataLoader plugin '{plugin_name}' is not available. If it "
                    f"belongs to an optional plugin package, that package must be "
                    f"installed in this environment. ({exc})"
                ) from exc
            timeframe = df.attrs.get(TIMEFRAME_ATTR)
            ctx = PipelineContext(df=df, symbol="", asset_class="")
            ctx = cls().execute(ctx, **params)
            df = ctx.df
            if timeframe is not None:
                df.attrs.setdefault(TIMEFRAME_ATTR, timeframe)

    return df
