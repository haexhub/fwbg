# Entscheidungen

- Die Engine berechnet Ausführungen. Ein Import fertiger Kennzahlen kann die Herkunft der Zahlen nicht belegen und wird zurückgewiesen.
- Verglichen werden abgeschlossene Ausbruchssignale mit allen zulässigen Kerzen. Ein vorab gewählter Horizont pro Aufruf vermeidet eine automatische Auswahl. Der Stoppfad ist optional.
- Der Startwert gehört zur Kapitalreihe. Sharpe mit Cash-Benchmark und unbereinigte Sharpe bleiben getrennt bezeichnet.
- Archivierte Skripte werden nicht erneut gestartet. Vor jedem Vergleich Karteninhalt, Konfiguration, Datenstand, Kosten, Fenster und frühere Holdout-Nutzung überprüfen. Bei divergierenden Registern zuerst Identitäten und Historie abgleichen.
