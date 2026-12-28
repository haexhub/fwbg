# Feature Specification — Vergleichbare Backtests und Ereignisstudien

Stand 28.12.2026 · Freigegebener Rahmen

## User Scenarios & Testing

### User Story 1 – Vergleichbare Ergebnisse (P1)

Als Forscher will ich pro Handelsmodell genau eine verbindliche Ausführung und Abrechnung. Ich möchte Signale und Regeln austauschen können, ohne die Berechnung der Performance zu ändern.

- Gegeben dieselben Eingaben, Kosten und Ausführungsregeln, liefern unterstützte Zugänge identische Ergebnisse. Jede Variante bleibt einzeln nachvollziehbar.
- Wer selbst berechnete Performance einreichen will, bekommt vor dem Eintrag einen nachvollziehbaren Fehler mit dem erlaubten Weg. Auch ein fehlgeschlagener offizieller Versuch bleibt protokolliert.
- Fehlt eine benötigte Orderart, wird zuerst die gemeinsame Ausführung erweitert. Die Projektregel wird als eigenes, prüfbares spaex-Atom vorgeschlagen.
- Historische Versuche bleiben lesbar und unverändert. Alte Skripte gelten als Archiv, ihre Ergebnisse benötigen eine erneute validierte Auswertung vor einem Vergleich.

### User Story 2 – Zuerst das Marktphänomen prüfen (P1)

Als Forscher will ich vor der Wahl von Stop, Ziel und Positionsgröße wissen, ob nach einem vorab festgelegten Ereignis eine ungewöhnliche Kursbewegung folgt.

- Für einen Ausbruch über oder unter die abgeschlossene vorherige Handelsspanne vergleiche ich die Bewegung ab dem nächsten Eröffnungskurs mit derselben Messung an allen zulässigen Zeitpunkten je Richtung.
- Pro vorab definiertem Horizont sehe ich Stichprobengröße, gerichtete Schlussbewegung, günstige und ungünstige Extrembewegung sowie den Abstand zur Referenz. Die Auswertung weist auf überlappende Beobachtungen hin.
- Eine Diagnose enthält keine handelbare Rendite, keine Rangfolge und keine automatische Wahl des besten Horizonts. Erst danach wird eine konkrete Strategie separat registriert und getestet.

### User Story 3 – Grenzfälle untersuchen (P2)

Als Forscher möchte ich knapp verfehlte Signale getrennt von Treffern sehen. Ein vorab festgelegtes Toleranzband in Einheiten der bisherigen Volatilität grenzt diese Fälle ab. Berührungen sind eindeutig zugeordnet. Eine Beobachtung löst keine fiktive Ausführung aus.

### Edge Cases

Leere Gruppen zeigen null Beobachtungen und keine Schätzwerte. Unvollständige Zukunftsfenster, fehlende Vorgeschichte und unbrauchbare Volatilität werden ausgeschlossen. Ungültige Parameter, fehlende Karte und unbegründete Wiederholungen scheitern vor der Auswertung. Der Stichtag ist exklusiv.

## Requirements

### Functional Requirements

- FR-01 Eine verbindliche Berechnung je Handelsmodell für Ausführung, Kosten, Risikogröße, Bewertung und Kennzahlen. Studien dürfen nur Daten, Ereignisse, Signale und Konfiguration liefern.
- FR-02 Unkontrollierte Ergebnisübernahmen sperren. Bestehende Registerpflichten, Duplikatkontrolle und historische Daten erhalten. Diagnosen und Performance getrennt erfassen.
- FR-03 Eine prüfbare Regel für neue Studien und Erweiterungen sowie einen Migrationsweg für alte Studien anbieten.
- FR-04 Ereignis, Referenz, Richtung, Horizont und Toleranz vor Datenzugriff registrieren. Nur abgeschlossene Kerzen zur Entscheidung verwenden.
- FR-05 Vergleich je Gruppe maschinenlesbar und im Terminal ausgeben. Positive und negative Bewegungen einbeziehen.
- FR-06 Zeitliche Kausalität, Kosten, Abrechnung und Registergrenzen an nachvollziehbaren künstlichen Kursfolgen überprüfen.

### Key Entities

Eine Forschungsfrage besitzt eine Karte und registrierte Messvorschriften. Ein Ereignis hat Entscheidungszeit, Richtung und Abstand zur Schwelle. Eine Beobachtung besitzt einen vollständigen Messzeitraum. Ein Backtest besitzt zusätzlich Ausführungen und eine Kapitalentwicklung.

## Success Criteria

### Measurable Outcomes

- SC-01 Kein direkter Import eigenständig berechneter Studienkennzahlen über den bisherigen Studieneingang gelingt. Alte Einträge bleiben lesbar.
- SC-02 Für jede unterstützte Richtung stimmen alle Messgrößen der Referenzfälle mit der Handrechnung überein. Veränderungen ab Stichtag beeinflussen kein Ergebnis.
- SC-03 Eine identische Wiederholung ohne Grund wird abgewiesen. Geänderte Messvorschriften sind unterscheidbar.
- SC-04 Ein dokumentiertes Beispiel führt von der Frage über die Diagnose zum zentralen Strategieprozess. Die Regel ist separat prüfbar.

## Assumptions

Der erste Ausbau verwendet einen Referenzfall für Ereignisse. Handel mit Einzelpositionen und Portfoliogewichten benötigt unterschiedliche fachliche Modelle. Historische Strategien werden nach Prüfung der Reproduzierbarkeit einzeln überführt. Eine neue Parametergittersuche gehört nicht zum Auftrag. Private Inhalte bleiben außerhalb des öffentlichen Projekts.

## Umsetzungsphasen und Abnahme

1. Atom und Sperre für den Import externer Ergebnisse. Der Test umfasst auch fehlgeschlagene Läufe und Holdout-Importe.
2. Referenzfälle prüfen Gebühren, Kurslücken, gleichzeitige Treffer und Kapitalverlauf.
3. Gemeinsame Berechnungen verwenden. Ein Verlust direkt nach dem Start zählt in allen Modellen zum Drawdown.
4. Eine Ereignisstudie vergleicht Ausbrüche mit der Referenz.
5. Knapp verfehlte Signale und der Kurs nach einem Stop werden getrennt gemessen. Erst spätere Kerzen zählen als Erholung. Ein Stop ohne Nachbeobachtung zählt nicht als gescheiterte Erholung.
6. Historische Kandidaten anhand der gespeicherten Regeln prüfen. Nur reproduzierbare und zugelassene Varianten erneut ausführen und Abweichungen privat dokumentieren. Keine neue Holdout-Sichtung.
