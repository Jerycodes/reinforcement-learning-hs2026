# Präsentation: Skizze

Leitfrage: **Was haben wir über RL gelernt, und wie haben wir die Theorie angewendet?**

Pro Folie: Titel = Kernaussage, höchstens 3 Punkte, ein Bild. Dauer ca. 15 min, ohne Folien 8 und 11 ca. 12.

---

## 1 · Niemand zeigt ihm, wie man fährt (1 min)
**Bild:** beste Runde, Verfolgerkamera
- Roggwil, 640 m: schnellste Runde ohne Bandenkontakt
- Keine Ideallinie, keine Fahrdaten, nur Rückmeldung

## 2 · Das Problem als MDP (1.5 min)
**Bild:** Agent-Umgebung-Schleife

| | bei uns |
|---|---|
| Zustand | 30 Werte: Lidar, Tempo, Kurven voraus |
| Aktion | Lenken, Gas/Bremse (stetig) |
| Reward | + 1 pro Meter, − 20 Bande |
| γ | 0.99 ≈ 5 s Horizont |

- Die Formulierung entscheidet mehr als der Algorithmus

## 3 · Man bekommt, was man belohnt (1.5 min)
**Bild:** Kurve innen schneiden = gleiche Meter, kürzerer Weg
- Nur Fortschritt belohnt: Die Ideallinie entsteht von selbst
- Reward Hacking: Mit Mittelpunkt-Regel hing das Kart 0.8 m in der Bande
- Zusätzliche Strafen (Zeit, Drift) brachten nichts

## 4 · Von der Tabelle zum Netz: PPO (2 min)
**Bild:** Actor-Critic-Schema
- Q-Tabelle unmöglich bei stetigem Zustand: Funktionsapproximation
- Actor wählt die Aktion, Critic V(s) bewertet (Bellman), Advantage zeigt "besser als erwartet"
- PPO einmal selbst implementiert und gegen Stable-Baselines3 geprüft

## 5 · Vom Abflug zur Rundenzeit (1.5 min)
**Bild:** Lernkurve und 4 Trainingsstände im Viewer
- Präsentationslauf: erste Runde nach 500 000 Schritten, 52.15 s nach 28.8 Mio. Bestes Modell (gleiche Config, anderer Seed): 51.85 s
- Exploration früh sichtbar, Lernkurve verrauscht: bestes Modell nach Rundenzeit wählen

## 6 · Experimente brauchen faire Vergleiche (1 min)
**Bild:** Experiment-Tabelle (γ, Zeitstrafe, Drift-Strafe)
- Streuung zwischen Seeds ist gross, ein Lauf beweist nichts
- Gleiche Seeds, gleiches Budget, Kontrollgruppe
- Bester Gewinn: 0.05 s pro Runde

## 7 · Schneller als die Ideallinie (1 min)
**Bild:** Balken: Mittellinie 71.6 s, Ideallinie 54.6 s, **Agent 51.85 s**, Optimum 49.6 s

## 8 · Anderes Problem, gleiches Werkzeug: Boxenstrategie (1 min)
**Bild:** kein Stopp 1142 s gegen ein Stopp 953 s
- Neuer MDP: eine Entscheidung pro Runde, γ = 1 (nur Gesamtzeit zählt)
- Shaping darf das Ziel nicht verändern
- Gelernter Vorteil noch nicht nachgewiesen

## 9 · Echte Physik ist für Menschen unfahrbar (1.5 min)
**Bild:** Kart dreht sich mit Tastatur
- Realistische Reifenphysik, die KI dosiert 20-mal pro Sekunde stufenlos, die Tastatur kennt nur an/aus
- 12 Runden mit Tastatur, keine gültig (beste 62.5 s), die KI fährt 51.85 s
- Deshalb eine zweite, einfachere Physik fürs Spiel

| | Training | Arcade |
|---|---|---|
| Fahrmodell | Reifenkräfte, Rutschen | kein Rutschen ausser Drift |
| Bande | Abflug | kostet nur Tempo |
| Extras | keine | Drift, Boost |

## 10 · Neue Physik, neu lernen (2 min)
**Bild:** Lernkurve Arcade, Tabelle Multi-Agent
- Neue Physik = neuer MDP (50 Werte, 4 Aktionen): Die alte Policy passt nicht, Training von vorn
- Solo: 31.2 s nach 30 Mio Schritten, bester Regelbot 43.0 s
- Gegen andere Karts: kein Fortschritt. Versuch 1 verlernte die Solo-Runde (zu hohe Lernrate), Gegner zu schwach für ein Lernsignal

## 11 · Mensch gegen KI, live (2 min, optional)
**Bild:** Rennen öffnen, oder «KI zuschauen» (Original oder Arcade): die KI fährt allein eine Runde, R = neue Runde

## 12 · Was wir mitnehmen (1 min)
1. Die Formulierung des MDP entscheidet
2. Der Agent optimiert den Reward, nicht unsere Absicht
3. Deep RL macht stetige Probleme lösbar
4. RL ist verrauscht: nur faire Vergleiche zählen
5. Lernbar ist nicht gleich spielbar

---

## Offene Punkte
- Vortragsdauer klären: Folien 8 und 11 streichen?
- Mehr menschliche Runden fahren, Clip vom Dreher aufnehmen
- `arcade.json` neu bauen (enthält erst 1.75 von 4 Mio Schritten)
- Neue Grafiken: Folien 3, 4, 6, 9
