# Tasks — Vergleichbare Forschung

## 1. Regel und Eingang

- [x] T001 [US1] Atom im Publisher unter fwbg-research/ und Übergang in AGENTS.md vorschlagen und Komposition prüfen.
- [x] T002 [US1] tests/research/test_study.py und src/fwbg/research/study.py auf Ablehnung externer Ergebnisse umstellen. record_analysis mit tests/research/test_analyze_cli.py prüfen.

## 2. Referenzfälle

- [x] T003 [US1] tests/simulation/ prüfen und Modellvergleich in tests/test_metrics_utility.py anlegen.

## 3. Gemeinsame Berechnung

- [x] T004 [US1] src/fwbg/portfolio/engine.py und src/fwbg/optimization/sleeves.py auf utils.metrics umstellen und Vorzeichen prüfen.

## 4. Ereignis

- [x] T005 [US2] Gruppen und Referenz in tests/exploration/test_events.py und src/fwbg/exploration/events.py umsetzen.
- [x] T006 [US2] analyze_asset und format_terminal_output in src/fwbg/exploration/exit_analyzer.py erweitern, danach run_analyze in src/fwbg/cli/_analyze.py anbinden. CLI-Fenster und Duplikate testen.

## 5. Toleranz

- [x] T007 [US3] In src/fwbg/exploration/events.py Beinahetreffer und spätere Zielberührungen mit dem gemeinsamen Kern auswerten. tests/exploration/test_events.py ergänzen.

## 6. Historie

- [x] T008 [US1] Private strategies/ und trials.jsonl auf Identität und ausführbare Regeln prüfen.
- [ ] T009 [US1] Nach Registerabgleich geeignete historische Regeln privat erneut ausführen und dokumentieren.

## Abschluss

- [x] T010 Gesamttests und Diff im Worktree prüfen.

Die Phasen bauen aufeinander auf. T010 kann unabhängig von einer gesperrten Wiederholung ausgeführt werden.
