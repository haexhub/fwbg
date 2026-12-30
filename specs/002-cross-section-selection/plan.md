# Implementation Plan — Aktienauswahl aus vielen Titeln

## Summary

User Story 1 aus [spec.md](spec.md): ein Unterbefehl `python -m fwbg.portfolio.cli select`. User Story 2 (Holdout) folgt
als eigener Plan, weil `register_trial` Holdout-Importe abweist und ein neuer Weg durch die Sperre nötig ist.

## Technical Context

Python, NumPy, pandas, pytest. Keine neuen Abhängigkeiten. Tests zuerst, mit Handrechnungen.

Konfiguration (`schema_version` 1): `name`, `base_currency`, `prices`, `signals`, `exits`, `benchmark` (CSV-Pfade),
`rebalance` (`monthly` | `weekly`), `top_n`, `min_raw_price`, `min_dollar_volume`, `one_way_cost_bps`, `min_fee`,
`max_volume_share`, `initial_capital`, `missing_exit_return`, `random_draws`, `seed`, `max_signal_age_days`, `max_gap_sessions`. Alle Pflicht.

Ablauf je Umschichtung: zulässig ist, wer am Entscheidungstag Kurs und Umsatz erfüllt (Umsatz: Median der letzten
20 Handelstage) und ein Signal mit `known_date` davor hat, je Titel das jüngste. Die `top_n` höchsten Werte, bei
Gleichstand nach Symbol. Neue Titel werden gleich groß gekauft; ein weiter gewählter Titel wird nicht nachjustiert. Ein gehaltener Titel ohne
Kurs geht nach seinem Abgangseintrag ab, sonst nach `max_gap_sessions` Handelstagen mit `missing_exit_return`. Eine
Zufallsauswahl tauscht nur dann, wenn die echte Auswahl tauscht. `universe` trägt nur anteilige Kosten (Maßstab, nicht
handelbar). Die Umsatzklasse gilt beim Ziehen, nicht fortlaufend; ist dort kein anderer Titel frei, wird
aus einer anderen Klasse gezogen. Ins Register geht der feste Platzhalter `UNIVERSE`
als Symbol, damit Umbenennen keinen neuen Lauf ergibt; das Universum ist über die Prüfsumme der Preise
festgehalten. Ergebnisreihen: `selection`, `universe`, `benchmark`, `cash`; die Zufallsauswahlen als
Verteilung der Jahresrendite mit dem Anteil, der die Auswahl erreicht.

## Constitution Check

Arbeit im Worktree `.worktrees/cross-section-selection`. Öffentliches Repository: nur erfundene Testdaten, keine
Forschungsergebnisse, keine lokalen absoluten Pfade. Performance entsteht allein in der gemeinsamen Engine. Der Graph
wurde befragt; er zeigt keine vorhandene Titelauswahl. Kein Verstoß.

## Reuse

### Reused as it is

- src/fwbg/portfolio/engine.py `summarize` für Rendite, Rückgang und Sharpe.
- src/fwbg/portfolio/data.py `file_fingerprint` für die Herkunft der Eingaben.
- src/fwbg/portfolio/robustness.py `_check_series` für den Vorzeichentest der Monatsrenditen gegen den Vergleich.
- src/fwbg/research/analysis.py `record_analysis` über das Portfolio-Gate.

### Extended

- src/fwbg/portfolio/research.py `gate_portfolio_command` und `_describe` erhalten den Fall `select` (Prüfsummen aller
  Eingaben). Vorhandene Befehle bleiben unverändert.
- src/fwbg/portfolio/cli.py `main` erhält den Unterbefehl `select`.

### New

- src/fwbg/portfolio/selection.py: Einstellungen und Handelsablauf. `run_portfolio` verlangt lückenlose Preise und feste
  Gewichte; eine Erweiterung würde seinen Vertrag für alle Aufrufer ändern. `_rebalance` setzt Kosten als reinen Anteil an
  und kennt weder Mindestprovision noch Umsatzgrenze.
- src/fwbg/portfolio/selection_run.py: Konfiguration, Lesen der langen CSV-Dateien, Ausgaben. `read_daily_csv` liest nur
  breite Zahlentabellen; `run_experiment` ist an die Monatsregeln gebunden.
- tests/test_portfolio_selection.py.

## Complexity Tracking

Keine Abweichung.
