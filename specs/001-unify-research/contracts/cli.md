# CLI

fwbg analyze ASSET --event-lookback N --max-bars H --near-atr B [--stop-atr S --target-atr T] --research-id ID --note TEXT

N und H sind positive ganze Zahlen. B ist endlich und nicht negativ. S und T sind gemeinsam anzugeben und positiv endlich. Ohne Ereignisoptionen bleibt die MFE/MAE-Analyse unverändert. Ereignisse erhalten eine eigene Ausgabedatei. Alle effektiven Messparameter gehören zum Fingerprint. Ein Duplikat braucht --reason.

Bericht je Versuch unter `OUTPUT/CARD/TRIAL/SYMBOL_TIMEFRAME.events.json`. Fehlende Kurse, widersprüchliche Kerzen und doppelte Zeitstempel im Auswertungsfenster führen zum Abbruch.
