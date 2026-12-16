# Präsentation: Skizze

Leitfrage: **Was haben wir über RL gelernt, und wie haben wir die Theorie angewendet?**

Pro Folie: Titel = Kernaussage, höchstens 3 Punkte, ein Bild. Dauer ca. 19 min, ohne Folien 10 und 14 ca. 16.

---

## 1 · Niemand zeigt ihm, wie man fährt (1 min)
**Bild:** beste Runde, Verfolgerkamera
- Roggwil, 640 m: schnellste Runde ohne Bandenkontakt
- Keine Ideallinie, keine Fahrdaten, nur Rückmeldung

## 2 · Was ein Unternehmen davon hat (1 min)
**Bild:** vier Karten mit Verweis aufs Projekt
- Zielkunde Race-Inn Roggwil: 1) Fahrer-Coaching (Linie, Bremspunkte, Geist), 2) Rennstrategie
  (Boxenstopps bei Firmen-Events; F1 2026: ~50 % elektrische Leistung, lernende Software teilt die
  Energie ein), 3) Attraktion «Fahr gegen die KI», 4) Machbarkeit (Laptop, ~1 h Training, Browser)
- Bezug zum Bewertungsraster (Woche 1, S. 8): Use Case für Unternehmen, Originalität, Machbarkeit

## 3 · Das Problem als MDP (1.5 min)
**Bild:** Agent-Umgebung-Schleife

| | bei uns |
|---|---|
| Zustand | 30 Werte: Lidar, Tempo, Kurven voraus |
| Aktion | Lenken, Gas/Bremse (stetig) |
| Reward | + 1 pro Meter, − 20 Bande |
| γ | 0.99 ≈ 5 s Horizont |

- Die Formulierung entscheidet mehr als der Algorithmus

## 4 · Man bekommt, was man belohnt (1.5 min)
**Bild:** Kurve innen schneiden = gleiche Meter, kürzerer Weg
- Nur Fortschritt belohnt: Die Ideallinie entsteht von selbst
- Reward Hacking: Mit Mittelpunkt-Regel hing das Kart 0.8 m in der Bande
- Zusätzliche Strafen (Zeit, Drift) brachten nichts

## 5 · Gleicher Fehler, anderes Werkzeug: Q-Learning → PPO (2 min)
**Bild:** Q-Learning-Formel (Vorlesung W5, S. 40), Vorhersagefehler δ = r + γ·V(s′) − V(s) (S. 36–37), Tabelle Vorlesung → Kart
- Q-Learning braucht eine Tabelle und das max über alle Aktionen, bei stetigem Lenken unmöglich
- Der Vorhersagefehler bleibt: trainiert den Critic, als Advantage verbessert er die Policy
- ε-greedy entspricht bei uns der Gauss-Streuung σ

## 6 · Von der Tabelle zum Netz: PPO (2 min)
**Bild:** Actor-Critic-Schema
- Q-Tabelle unmöglich bei stetigem Zustand: Funktionsapproximation
- Actor wählt die Aktion, Critic V(s) bewertet (Bellman), Advantage zeigt "besser als erwartet"
- PPO einmal selbst implementiert und gegen Stable-Baselines3 geprüft

## 7 · Vom Abflug zur Rundenzeit (1.5 min)
**Bild:** Lernkurve und 4 Trainingsstände im Viewer
- Präsentationslauf: erste Runde nach 500 000 Schritten, 52.15 s nach 28.8 Mio. Bestes Modell (gleiche Config, anderer Seed): 51.85 s
- Exploration früh sichtbar, Lernkurve verrauscht: bestes Modell nach Rundenzeit wählen

## 8 · Experimente brauchen faire Vergleiche (1 min)
**Bild:** Experiment-Tabelle (γ, Zeitstrafe, Drift-Strafe)
- Streuung zwischen Seeds ist gross, ein Lauf beweist nichts
- Gleiche Seeds, gleiches Budget, Kontrollgruppe
- Bester Gewinn: 0.05 s pro Runde

## 9 · Schneller als die Ideallinie (1 min)
**Bild:** Balken: Mittellinie 71.6 s, Ideallinie 54.6 s, **Agent 51.85 s**, Optimum 49.6 s

## 10 · Anderes Problem, gleiches Werkzeug: Boxenstrategie (1 min)
**Bild:** kein Stopp 1142 s gegen ein Stopp 953 s
- Neuer MDP: eine Entscheidung pro Runde, γ = 1 (nur Gesamtzeit zählt)
- Shaping darf das Ziel nicht verändern
- Gelernter Vorteil noch nicht nachgewiesen

## 11 · Echte Physik ist für Menschen unfahrbar (1.5 min)
**Bild:** Kart dreht sich mit Tastatur
- Realistische Reifenphysik, die KI dosiert 20-mal pro Sekunde stufenlos, die Tastatur kennt nur an/aus
- 12 Runden mit Tastatur, keine gültig (beste 62.5 s), die KI fährt 51.85 s
- Deshalb eine zweite, einfachere Physik fürs Spiel

| | Training | Arcade |
|---|---|---|
| Fahrmodell | Reifenkräfte, Rutschen | kein Rutschen ausser Drift |
| Bande | Abflug | kostet nur Tempo |
| Extras | keine | Drift, Boost |

## 12 · Neue Physik, neu lernen (2 min)
**Bild:** Lernkurve Arcade, Tabelle MDP Original → Arcade
- Neue Physik = neuer MDP: Die alte Policy passt nicht, Training von vorn
- Zustand 50 Werte (30 wie bisher + Boost-Energie, Drift-Ladung, 5 Kart-Daten + 3 Gegner-Plätze à 4, solo leer), Aktionen 4 (Lenken, Gas, Drift, Boost), Reward + Zeitstrafe −0.2/s und +10 im Ziel, 30 Hz mit γ 0.993 = gleicher Horizont, Kart und Reifen pro Episode zufällig
- Solo: 31.2 s nach 30 Mio Schritten, bester Regelbot 43.0 s

## 13 · Zwei Physiken, zwei Fahrstile (1 min)
**Bild:** zwei Viewer nebeneinander, je eine fliegende Runde: Original (`lap_original.json`, 51.85 s) und Arcade (`lap_arcade.json`, 31.2 s), erzeugt von `scripts/build_show.py`
- Original: am Grip-Limit, keine Bande erlaubt
- Arcade: grössere Strecke, Drift und Boost
- Gleiches Rezept, je eigener MDP, beide von null trainiert

## 14 · Mensch gegen KI, live (2 min, optional)
**Bild:** Rennen öffnen, oder «KI zuschauen» (Original oder Arcade): die KI fährt allein eine Runde, R = neue Runde

## 15 · Was wir mitnehmen (1 min)
1. Die Formulierung des MDP entscheidet
2. Der Agent optimiert den Reward, nicht unsere Absicht
3. Deep RL macht stetige Probleme lösbar
4. RL ist verrauscht: nur faire Vergleiche zählen
5. Lernbar ist nicht gleich spielbar

---

## Offene Punkte
- Vortragsdauer klären: Folien 10 und 14 streichen?
- Mehr menschliche Runden fahren, Clip vom Dreher aufnehmen
- `arcade.json` neu bauen (enthält erst 1.75 von 4 Mio Schritten)
- Neue Grafiken: Folien 4, 6, 8, 11
