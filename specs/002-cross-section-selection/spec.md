# Feature Specification — Aktienauswahl aus vielen Titeln

Stand 29.12.2026 · Inhalt mit den drei Vorschlägen des Entwurfs freigegeben

## User Scenarios & Testing

### User Story 1 – Eine Auswahlregel auswerten (P1)

Als Forscher liefere ich Kurse, Signale mit Bekanntgabetag, Abgänge und einen Vergleichswert. Die gemeinsame Engine wählt,
handelt und rechnet. Mein Studiencode rechnet keine Performance.

- Am Entscheidungstag zählen nur Signale, deren `known_date` davor liegt, und Kurse bis zu diesem Tag.
- Ein in die Zukunft geänderter Kurs oder ein spätes Signal ändert keine frühere Entscheidung.
- Gleiche Eingaben ergeben gleiche Trades.
- Daneben stehen immer: Vergleichswert gehalten, alle zulässigen Titel gleich gewichtet, Zufallsauswahlen gleicher Größe
  aus denselben Umsatzklassen.

### User Story 2 – Einmaliger Blick auf zurückgehaltene Daten (P2)

Als Forscher prüfe ich eine eingefrorene Auswahlregel einmal auf Daten nach dem Stichtag der Karte, mit denselben
Regeln für Wiederholungen wie beim Strategie-Runner. Eigene Lieferung nach User Story 1.

### Edge Cases

Titel kommt neu dazu oder verschwindet nach dem Kauf (mit und ohne Abgangseintrag); weniger zulässige Titel als Plätze;
kein Titel zulässig (bar); Order größer als der zulässige Anteil am Tagesumsatz; fehlender Kurs am Ausführungstag
(kein Kauf); Kurslücke bei gehaltenem Titel (letzter Kurs gilt, Verkauf erst beim nächsten Kurs oder Abgang).

## Requirements

- FR-001: Nur Käufe, gleich gewichtet, Umschichtung monatlich oder wöchentlich, Ausführung zum Schluss des Tages nach
  der Entscheidung, eine Währung, kein Hebel.
- FR-002: Mindestkurs (unbereinigt), Mindestumsatz, Kosten je Seite, Mindestprovision, Höchstanteil am Tagesumsatz,
  Startkapital, `top_n` und Verlust bei Abgang ohne Eintrag stehen in der Konfiguration. Keine Standardwerte.
- FR-003: Kein Titel wird wegen späterer Daten entfernt.
- FR-004: Ohne Steuer; der Bericht sagt das.
- FR-005: Jeder Lauf steht vor dem Lesen der Kurse im Register, mit Prüfsummen aller Eingaben, und sieht nur Daten vor
  dem Stichtag.
- FR-006: Der Bericht nennt, wie viele Titel ohne Abgangseintrag verschwanden.

## Success Criteria

- SC-001: Von Hand nachgerechnete Fälle für Kauf, Verkauf, Kosten, Mindestprovision und Abgang stimmen.
- SC-002: Tests belegen, dass spätere Daten frühere Entscheidungen nicht ändern.

## Assumptions

Die Vollständigkeit verschwundener Titel in den US-Kursdaten ist unbekannt und wird vor der ersten Studie gemessen.
Leerverkäufe, Intraday, Währungen, Steuer und ereignisbezogene Haltedauern gehören nicht dazu.
