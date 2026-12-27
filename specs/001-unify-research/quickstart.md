# Prüfung

In der Projektumgebung mit installierten Testabhängigkeiten ausführen.

    python -m pytest tests/research tests/exploration tests/simulation tests/test_metrics_utility.py

Die Tests verwenden temporäre Register und künstliche Daten. Erwartet werden eine Ablehnung externer Kennzahlen, reproduzierbare Ereignisgruppen und identische Drawdown-Beträge. Für eine reale Untersuchung zuerst die private Karte und die Herkunft der Daten prüfen. Danach den [CLI-Vertrag](contracts/cli.md) verwenden. Erst nach der Diagnose die vorab festgelegte Regel mit der zentralen Strategie-CLI und --check prüfen und separat registriert ausführen.
