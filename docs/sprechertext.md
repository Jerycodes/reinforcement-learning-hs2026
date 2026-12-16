# Sprechertext zur Präsentation

Zu `viewer/show/index.html`. Regieanweisungen in *[Klammern]*.

---

## 1 · Niemand zeigt ihm, wie man fährt

*[Video läuft]*

Was ihr hier seht, ist ein Go-Kart auf dem Race-Inn in Roggwil, gefahren von einem neuronalen Netz. Niemand hat ihm gezeigt, wie man fährt: keine Ideallinie, keine Fahrdaten, nur die Rückmeldung, ob es gut oder schlecht war. Das Ziel ist die schnellste Runde ohne Bandenkontakt. Wir zeigen euch heute, was wir dabei über Reinforcement Learning gelernt haben.

## 2 · Was ein Unternehmen davon hat

Wofür braucht das ein Unternehmen? Unser Zielkunde ist das Race-Inn selbst. Kundinnen und Kunden können ihre Linie und Bremspunkte neben der KI sehen und gegen sie als Geist fahren. Bei Firmen-Events lassen sich Boxenstopps planen, in der Formel 1 ist das ab 2026 sogar zentral, weil lernende Software dort die elektrische Energie einteilt. Und «Fahr gegen die KI» ist eine Attraktion für Besucher. Das Ganze ist machbar: Eine Stunde Training auf einem Laptop reicht, und alles läuft im Browser.

## 3 · Das Problem als MDP

Bevor man etwas trainieren kann, muss man das Problem als MDP formulieren. Der Agent sieht 30 Werte, vor allem Lidar-Strahlen, die den Abstand zur Bande messen, dazu sein Tempo und den Verlauf der nächsten Kurven. Daraus wählt er 20-mal pro Sekunde, wie stark er lenkt und Gas gibt. Für jeden Meter Fortschritt gibt es einen Punkt, an der Bande minus 20. Mit Gamma 0.99 schaut er etwa 5 Sekunden voraus. Diese Formulierung war am Ende wichtiger als die Wahl des Algorithmus.

## 4 · Man bekommt, was man belohnt

Wir belohnen also nur Fortschritt. Trotzdem fährt das Kart eine Ideallinie, denn wer eine Kurve innen schneidet, sammelt dieselben Meter auf kürzerem Weg und ist damit schneller. Der Agent nimmt aber auch jede Lücke im Reward mit: Solange wir nur den Mittelpunkt des Karts geprüft haben, fuhr er mit dem halben Kart in der Bande. Und zusätzliche Strafen für Zeit oder Drift haben nichts gebracht.

## 5 · Gleicher Fehler, anderes Werkzeug

In der Vorlesung haben wir Q-Learning kennengelernt: eine Tabelle mit einem Wert pro Zustand und Aktion, dazu das Maximum über alle Aktionen. Bei uns geht beides nicht, denn Lenken und Gas sind stetig, es gäbe unendlich viele Zeilen. Was bleibt, ist der Vorhersagefehler: Reward plus der abgezinste Wert des nächsten Zustands, minus das, was wir erwartet hatten. Genau dieser Fehler trainiert auch unser Netz. Und wo die Vorlesung mit Epsilon-greedy exploriert, streut unser Agent seine Aktionen zufällig.

## 6 · Von der Tabelle zum Netz

Konkret nutzen wir PPO, ein Actor-Critic-Verfahren. Der Actor wählt Lenkung und Gas, der Critic schätzt, wie viel Return noch zu erwarten ist. Ist der Vorhersagefehler positiv, war die Aktion besser als erwartet und wird wahrscheinlicher, sonst unwahrscheinlicher. Das Clipping hält jeden Schritt klein. Um das wirklich zu verstehen, haben wir PPO einmal selbst implementiert und mit Stable-Baselines3 verglichen.

## 7 · Vom Abflug zur Rundenzeit

*[Vier Trainingsstände starten]*

So sieht das Lernen aus: Nach 200 000 Schritten fliegt das Kart früh ab, nach 5 Millionen schafft es die Runde in 54 Sekunden, nach 30 Millionen in gut 52. Weil die Lernkurve so stark rauscht, wählen wir das beste Modell nach der Rundenzeit aus. Unser Bestwert liegt bei 51.85 Sekunden.

## 8 · Nur faire Vergleiche zählen

Dieses Rauschen hat auch unsere Experimente geprägt. Derselbe Lauf mit anderem Seed streut um 0.2 Sekunden, während manche Effekte nur 0.02 betrugen. Wir haben deshalb nur noch mit gleichen Seeds, gleichem Budget und Kontrollgruppe verglichen. Der beste echte Gewinn waren 0.05 Sekunden.

## 9 · Schneller als die Ideallinie

Zum Vergleich: Ein Fahrer auf der Mittellinie braucht 71.6 Sekunden, einer auf der berechneten Ideallinie 54.6. Unser Agent ist mit 51.85 schneller, obwohl er diese Linie nie gesehen hat. Bis zum geschätzten Optimum fehlen noch gut 2 Sekunden.

## 10 · Boxenstrategie *(optional)*

Dasselbe Werkzeug passt auch auf ein ganz anderes Problem: wann man die Reifen wechselt. Hier gibt es nur eine Entscheidung pro Runde, und Gamma ist 1, weil nur die Gesamtzeit zählt. Ein Stopp spart in unserem Beispiel über drei Minuten. Die Pipeline steht, dass der Agent die Regeln schlägt, haben wir aber noch nicht gezeigt.

## 11 · Echte Physik ist für Menschen unfahrbar

*[Video: rot Mensch, blau KI]*

Natürlich wollten wir auch selbst gegen die KI fahren, und sind gescheitert. Die KI dosiert Lenkung und Gas stufenlos, die Tastatur kennt nur an oder aus. Von 12 Runden war keine ohne Bandenkontakt. Fürs Spiel haben wir deshalb eine einfachere Arcade-Physik gebaut.

## 12 · Neue Physik, neu lernen

Neue Physik heisst aber auch neuer MDP. Der Zustand wächst von 30 auf 50 Werte: Dazu kommen Boost-Energie, Drift-Ladung, die Kart-Daten und drei Plätze für Gegner, die solo leer bleiben. Als Aktionen kommen Drift und Boost dazu. Der Reward bleibt im Kern gleich, ergänzt um eine kleine Zeitstrafe und einen Zielbonus. Und weil die Arcade mit 30 statt 20 Hz läuft, haben wir Gamma auf 0.993 erhöht, damit der Horizont bei etwa 5 Sekunden bleibt.

Die alte Policy passt da nicht mehr, wir mussten von vorn trainieren. Allein fährt der Agent jetzt 31.2 Sekunden, der beste Regelbot 43.

## 13 · Zwei Physiken, zwei Fahrstile

*[Beide Runden laufen nebeneinander]*

Hier fahren beide Bots je eine Runde. Links die Original-Physik: Das Kart fährt am Grip-Limit und muss jede Berührung der Bande vermeiden. Rechts die Arcade: grössere Strecke, viel höheres Tempo, und der Bot setzt Drift und Boost selbst ein. Gleiches Rezept, aber zwei eigene MDPs, und beide Fahrstile hat der Agent von null gelernt.

## 14 · Mensch gegen KI *(optional)*

*[Rennen öffnen oder «KI zuschauen»]*

Wer will, kann es jetzt selbst versuchen, mit WASD oder den Pfeiltasten.

## 15 · Was wir mitnehmen

Was nehmen wir mit? Die Formulierung des MDP entscheidet. Der Agent optimiert den Reward, nicht unsere Absicht. Deep RL macht stetige Probleme überhaupt erst lösbar. Weil RL so verrauscht ist, zählen nur faire Vergleiche. Und was lernbar ist, ist noch lange nicht spielbar.

Das alles gilt mit Einschränkungen: nur Simulation, eine Strecke, wenige Seeds. Danke, und jetzt gerne Fragen.
