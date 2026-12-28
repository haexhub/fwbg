# Implementation Plan — Vergleichbare Forschung

## Summary

Die sechs freigegebenen Schritte aus [spec.md](spec.md) bilden die Reihenfolge. Die öffentliche Plattform erhält die technischen Sperren. Die private Forschung bleibt getrennt.

## Technical Context

Python, NumPy, pandas, Numba, pytest und der vorhandene JSONL-Registervertrag. Keine neuen Abhängigkeiten. Zuerst wird der externe Ergebniseingang gesperrt. Handrechnungen prüfen die Abrechnung vor der Zusammenführung. Ereignismessungen erhalten vollständige Fenster, eine Referenz je Richtung und optional eine Stop-Diagnose. Historische Vergleiche setzen eine eindeutige Kartenidentität voraus.

## Constitution Check

Worktrees und reviewfähige Diffs für Atom und Projektregeln. Lokale Verzeichnisse erscheinen in keinem eingecheckten Beispiel. Keine privaten Daten, Zugangsdaten oder beweglichen externen Versionsverweise. Die Spec-Kit-Verfassung enthält Platzhalter. Der Graph wurde vor der Planung befragt. Die Umstellung des bisherigen Studieneingangs ist ausdrücklich freigegeben.

## Reuse

### Reused as it is

- src/fwbg/research/analysis.py:71 record_analysis und src/fwbg/cli/_analyze.py:113 _record_analysis für Gate, Stichtag und Duplikate.
- src/fwbg/exploration/exit_analyzer.py:185 _compute_atr und src/fwbg/exploration/mfe_mae.py:12 compute_mfe_mae für Volatilität und Extrema.
- src/fwbg/simulation/numba_core.py:193 _simulate_trade_numba und :81 _entry_levels für Stop, Ziel und Kollision.
- src/fwbg/utils/metrics.py:18 compute_drawdown_from_equity und :59 simulate_equity_from_returns für einheitliche Messung einschließlich Startwert.

### Extended

- src/fwbg/research/study.py:59 register_trial sperrt externe Kennzahlen und Holdout-Importe. record_analysis übermittelt weiterhin leere Kennzahlen. Alte Skripte werden archiviert.
- src/fwbg/portfolio/engine.py:246 summarize und src/fwbg/optimization/sleeves.py:287 portfolio_metrics nutzen gemeinsame Hilfen und behalten die dokumentierten Ausgabevorzeichen.
- src/fwbg/exploration/exit_analyzer.py:21 analyze_asset und :116 format_terminal_output unterstützen eine optionale Ereignisstudie für src/fwbg/cli/_analyze.py:16 run_analyze. Bestehende API-Aufrufe bleiben unverändert.

### New

- src/fwbg/exploration/events.py gruppiert vollständige Beobachtungen und misst Erholung nach dem Stop. Die bestehende Extremwertanalyse arbeitet über alle Kerzen und enthält keine Ereignisgruppen oder zeitliche Reihenfolge nach dem Ausstieg.
- Publisher-Molekül fwbg-research/manifest.json und constitution.md für die projektspezifische Regel. Allgemeine Programmierregeln enthalten keine fachlichen Vorgaben zur Handelsausführung.

## Project Structure

[Messgrößen](data-model.md), [Entscheidungen](research.md), [CLI](contracts/cli.md), [Prüfung](quickstart.md). Tests im bestehenden tests/ Baum. Migration ausschließlich im privaten Register.

## Complexity Tracking

Keine zweite Simulation. Unterschiedliche Handelsmodelle behalten ihre Orderabläufe. Die deskriptive Referenz schließt Ereignisse ein und ist keine unabhängige Kontrollgruppe. Kein Signifikanzversprechen.
