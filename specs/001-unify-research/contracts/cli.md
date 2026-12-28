# CLI

fwbg analyze ASSET --event-lookback N --max-bars H --near-atr B [--stop-atr S --target-atr T] --research-id ID --note TEXT

N und H sind positive ganze Zahlen. B ist endlich und nicht negativ. S und T sind gemeinsam anzugeben und positiv endlich. Ohne Ereignisoptionen bleibt die MFE/MAE-Analyse unverändert. Ereignisse erhalten eine eigene Ausgabedatei. Alle effektiven Messparameter gehören zum Fingerprint. Ein Duplikat braucht --reason.

Bericht je Versuch unter `OUTPUT/CARD/TRIAL/SYMBOL_TIMEFRAME.events.json`. Fehlende Kurse, widersprüchliche Kerzen und doppelte Zeitstempel im Auswertungsfenster führen zum Abbruch.

Vor dem ersten Datenzugriff reserviert das Register den Versuch. Während der Berichtserstellung bleibt das Register für andere Schreibzugriffe gesperrt. Das Zielverzeichnis eines Versuchs muss neu sein. Bei gemeinsamem Ausgabepfad und gleichen IDs bricht der zweite Lauf ab. Für getrennte Register empfiehlt sich jeweils ein eigenes `--output-dir`. Erst wenn alle Dateien geschrieben sind, erhält der Versuch den Status `ok`. Fehler und unterbrochene Läufe zählen nach der Wiederherstellung als `failed`. Teildateien eines fehlgeschlagenen Versuchs sind zu verwerfen.
