# Beobachtungen

Der Schlusskurs bei t wird mit Hoch und Tief der vorangegangenen N Kerzen verglichen. Ein strikter Bruch ist ein Treffer. Berührung und Abstand bis einschließlich Toleranz sind ein Beinahetreffer. Alle Werte werden je Richtung am ATR(14) bei t normiert. Einstieg ist das Open von t+1. Schlussbewegung und Extrembewegungen reichen bis einschließlich t+H. Fehlende Zukunft wird ausgeschlossen.

Die Referenz enthält alle gültigen Zeitpunkte je Richtung. Jede Gruppe liefert Anzahl, mittlere gerichtete Schlussbewegung, Abstand zur Referenz, mittlere MFE und MAE. Leere Mittelwerte sind null im JSON-Sinn. Optionale Stop-Beobachtungen verwenden feste ATR-Distanzen ohne Transaktionskosten. Nach einem Stop zählen nur volle spätere Kerzen innerhalb des Horizonts. Auswertbar sind Stops vor der letzten Kerze.
