# Kart-RL – Reinforcement Learning auf der Kartbahn Race-Inn Roggwil

Gruppenprojekt Reinforcement Learning (HS 2026). Ein Go-Kart lernt per Reinforcement Learning,
die Indoor-Strecke Race-Inn Roggwil (640 m) so schnell wie möglich zu fahren. Ein zweiter Agent
entscheidet im Rennen, wann sich ein Boxenstopp lohnt. Dazu kommen ein Spielmodus «Mensch gegen KI»
und eine Präsentationsseite mit Live-Demo.

| Phase | Ziel | Status |
|---|---|---|
| 1 | Fahren lernen, schnellste Rundenzeit (`KartLap-v0`) | fertig – PPO `phase1_v2`, 30 Mio Schritte (68 min auf der CPU): **51.85 s** beste fliegende Runde, mit der strengen Bandenregel (siehe unten) |
| 2 | Rennen: Reifenverschleiss, Boxenstopps, Strategie (`KartStrategy-v0`) | Prototyp – ein Strategie-Agent (PPO) entscheidet vor jeder Runde «weiterfahren» oder «Reifen wechseln»; eine Reifenmischung, Soft/Medium/Hard noch offen ([Boxenstrategie](docs/boxenstrategie.md)) |
| 3 | Begrenzter Boost: wann, wo, wie viel | teilweise – nur im Arcade-Modus (`KartArcade-v2`): die Arcade-Policy steuert auch einen Boost mit begrenztem Vorrat; in `KartLap-v0` nicht umgesetzt |

Die Strecke wurde aus dem offiziellen Streckenplan extrahiert (siehe `docs/strecke.md`), die
Physik ist ein Einspurmodell mit Kart-Parametern (`docs/simulation.md`). Der Agent bekommt
**keine** Ideallinie vorgegeben – er sieht nur Lidar-Strahlen, Geschwindigkeit und die Kurven
voraus und wird für Fortschritt belohnt. Eine klassisch berechnete Ideallinie dient nur als
Vergleichsmassstab (`docs/ideallinie.md`).

![Strecke](docs/img/track_extraction.png)

## Use Case

Zielkunde: Race-Inn Roggwil (Indoor-Kartbahn, Firmen-Events und Rennen).

1. **Fahrer-Coaching:** Kundinnen und Kunden sehen Linie, Bremspunkte und Tempo neben der KI
   und fahren gegen sie als Geist.
2. **Rennstrategie:** Boxenstopps bei Firmen-Events und Langstreckenrennen planen. In der
   Formel 1 ist es dasselbe Problem: wann wie viel elektrische Energie einsetzen.
3. **Attraktion:** «Fahr gegen die KI» als Spiel für Besucher, allein oder mit bis zu fünf Personen.
4. **Machbarkeit:** Strecke aus dem öffentlichen Streckenplan, Training in gut einer Stunde auf
   einem Laptop ohne GPU, alles läuft im Browser.

## Setup (Python ≥ 3.10)

Mac/Linux:

```bash
git clone https://github.com/Jerycodes/reinforcement-learning-hs2026.git
cd reinforcement-learning-hs2026
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[train,dev]"
pytest -q                      # alle Tests grün = Setup ok
```

Windows (PowerShell):

```powershell
git clone https://github.com/Jerycodes/reinforcement-learning-hs2026.git
cd reinforcement-learning-hs2026
py -m venv .venv
.venv\Scripts\python -m pip install -e ".[train,dev]"
```

Unter Windows in den Befehlen unten `.venv\Scripts\python` statt `python` schreiben.

GPU ist nicht nötig: Das Netz ist klein, die Simulation läuft auf der CPU. Mehr CPU-Kerne =
schnelleres Training (`n_envs` in der Config anpassen).

## Präsentation

Folien mit Live-Demo im Browser (`viewer/show/`): Use Case, MDP, Reward, die Formeln aus der
Vorlesung, PPO, Ergebnisse, Boxenstrategie und KI-Rennen. Aufbau Folie für Folie:
`docs/praesentation_skizze.md`.

```bash
scripts/praesentation.sh          # Mac/Linux: KI-Rennen, Folien und Dashboard, öffnet den Browser
```

Windows, zwei Fenster:

```powershell
# Fenster 1: KI-Rennen und Folien
.venv\Scripts\python -m kart_rl.game --arcade --http 8000 --ws 8765 --ki-policy runs/phase1_v2/best.zip
# Fenster 2: Dashboard (Training)
.venv\Scripts\python -m kart_rl.dashboard --no-open --port 8080 --show-url "http://localhost:8000/viewer/show/?ws=8765&dash=8080"
```

Dann im Browser http://localhost:8000/viewer/show/?ws=8765&dash=8080 öffnen. Folien wechseln mit
Pfeiltasten oder Leertaste, `F` = Vollbild, `G` = Notfall-GIF. Die Daten der Folien liegen im
Repo; nach neuen Trainingsläufen mit `python scripts/build_show.py` neu erzeugen.

## Training starten und live zuschauen

```bash
# Training (Stable-Baselines3 PPO); --stream öffnet den 3D-Viewer im Browser und streamt alle Trainings-Karts
python train/train_sb3.py --config train/configs/phase1_ppo.yaml --stream

# optional in einem zweiten Terminal, 2D: fährt automatisch mit dem jeweils neuesten Checkpoint
python scripts/watch_training.py --run runs/phase1_ppo --follow

# Lernkurven
tensorboard --logdir runs
```

Im 3D-Viewer fährt ein Kart in Echtzeit den aktuellen Trainingsstand – man sieht zu, wie der Agent
von Update zu Update besser wird (Schritte, Episoden, beste Rundenzeit im HUD). Das Training selbst
läuft im Hintergrund mit 8 parallelen Umgebungen (nur fürs Tempo; es ist ein einzelner lernender
Agent) – `--stream-all` zeigt auch diese. Öffnet sich der Browser nicht von selbst:
http://localhost:8000/viewer/?live. Details, Replay-Modus und Parameter-Panel: `docs/viewer.md`.

Eigene PPO-Implementierung (gleiche Config, gleiche Umgebung, zum Vergleichen und Verstehen):

```bash
python train/ppo_scratch.py --config train/configs/phase1_ppo.yaml      # -> runs/phase1_scratch
```

Weitertrainieren ab Checkpoint (z. B. wenn jemand anderes weitermacht):

```bash
python train/train_sb3.py --config train/configs/phase1_ppo.yaml --resume runs/phase1_ppo/checkpoints/last.zip
python train/ppo_scratch.py --config train/configs/phase1_ppo.yaml --resume runs/phase1_scratch/checkpoints/last.pt
```

Wichtige Config-Werte (`train/configs/phase1_ppo.yaml`): `total_timesteps`, `n_envs`
(parallele Umgebungen ≈ CPU-Kerne), `ppo.*` (Hyperparameter), `env.*` (Reward, Episodenlänge).
Jeder Lauf schreibt nach `runs/<run_name>/`: `best.zip` (bestes Modell nach Rundenzeit),
`checkpoints/`, `eval.csv`, `tensorboard/`, `config.yaml`.

## Auswerten und anschauen

```bash
python scripts/evaluate.py runs/phase1_ppo/best.zip                   # Rundenzeiten vs. Referenzen
python scripts/evaluate.py runs/phase1_ppo/best.zip --render --follow # live im 2D-Fenster
python scripts/evaluate.py runs/phase1_ppo/best.zip --gif docs/img/agent.gif
python scripts/evaluate.py runs/phase1_ppo/best.zip --replay replays/agent.json   # für den 3D-Viewer
python scripts/evaluate.py --baseline raceline --baseline centerline  # die geskripteten Referenzfahrer
python scripts/play_baseline.py --follow                              # Referenzfahrer live
```

Referenz-Rundenzeiten (geskriptete Fahrer, gleiches Kart-Modell): Mittellinie 71.6 s,
berechnete Ideallinie 54.6 s, theoretisches Modell-Optimum ≈ 49.6 s. Der Agent (51.85 s) ist
schneller als der Ideallinien-Fahrer, weil dieser nur 80 % des Grips nutzt und 1.2 m Abstand
zur Bande hält (`docs/ideallinie.md`). Bis zum Optimum fehlen ihm noch gut 2 s.

**Bandenregel:** Kein Teil des Karts darf die Bande berühren – geprüft wird die ganze Kontur
(1.90 × 1.40 m), jeder Kontakt kostet −20 und beendet die Episode (`docs/simulation.md`).
`phase1_v2` ist mit dieser Regel trainiert. Die ersten Läufe (bis 40 Mio Schritte, 50.95 s)
entstanden noch mit der alten Regel (nur der Mittelpunkt zählte) und sind deshalb nicht direkt
vergleichbar. Eine weiter optimierte Fahr-Policy ist im gleichen 30-Runden-Test rund 0.05 s pro
Runde schneller als `phase1_v2` (`docs/fahrer_optimierung.md`).

## Experiment-Dashboard (ohne Terminal)

```bash
python -m kart_rl.dashboard            # öffnet http://localhost:8080/
```

Webseite zum Anlegen, Starten, Beobachten und Vergleichen von Experimenten: Lernrate und alle
anderen Hyperparameter, Reward-Gewichte, Lidar, Episodenlänge und Kart-Physik per Formular (mit
Erklärung und Basiswert), Trainer SB3/eigener PPO/PBT, Live-3D, Curriculum, Weitertrainieren.
Jeder Start schreibt `train/configs/<name>.yaml` und startet das Training als eigenen Prozess;
die Tabelle zeigt alle Läufe unter `runs/` mit Rundenzeit, Status, Log und Config, das Chart
vergleicht die Lernkurven. Configs + `runs/<name>/eval.csv` + `best.zip` pushen, dann sehen die
anderen die Läufe nach `git pull` in ihrem Dashboard und können darauf aufbauen (`docs/viewer.md`).

## Mehrere Personen auf einem Rechner (z. B. Mac Studio)

Alle Server hören nur auf `127.0.0.1`. Auf einem geteilten Rechner teilen sich alle Konten diese
Ports und die CPU. Drei optionale Umgebungsvariablen pro Konto (z. B. in `~/.zprofile`):

| Variable | Wirkung |
|---|---|
| `KART_RL_PORT_BASE=18100` | eigener Block von 100 Ports: Viewer +0, Websocket +1, TensorBoard-Vorschlag +6, Streams aus dem Dashboard +10 bis +29, Dashboard +80 |
| `KART_RL_MAX_ENVS=6` | CPU-Budget: höchstens so viele parallele Umgebungen pro Training (PBT: Worker × Envs) und gleich viele PyTorch-Threads fürs Update |
| `KART_RL_THREADS=2` | PyTorch-Threads explizit setzen |

Ohne die Variablen bleibt alles wie bisher. Fernzugriff: SSH-Tunnel auf die Ports des eigenen
Blocks (Dashboard +80, Streams +10 bis +29), dann `http://localhost:<Basis+80>/` im eigenen
Browser. Details: `kart_rl/multiuser.py`.

## Selbst fahren: Mensch gegen KI (Spiel-Modus)

**Arcade-Multiplayer.** Mit
`python -m kart_rl.game --arcade --http 8031 --ws 8796 --open`
startet ein agiler Spielmodus mit Drift, Boost und eigenen Karts für bis zu fünf
Teilnehmende pro privatem Raum, inklusive optionaler Bots. [Steuerung und Mehrspieler-Anleitung](docs/arcade_multiplayer.md).
Dieser Modus hat eigene Physik und eigene Ergebnisse. Eine eigene PPO-Policy (`train/train_arcade.py`,
`runs/arcade_v2/`) steuert dort neben Lenkung und Gas auch Drift und einen Boost mit begrenztem
Vorrat; das Phase-1-Training bleibt davon getrennt.

```bash
python -m kart_rl.game --policy runs/phase1_v2/best.zip --name Jeremy --open   # oder im Dashboard «Selbst fahren»
```

Dasselbe Kart, dieselbe Physik, dieselbe Bande – nur mit Tastatur (Pfeiltasten/WASD) statt Policy.
Das Modell fährt als Geist mit, Rundenzeiten werden verglichen und geloggt (`runs/human/laps.csv`,
Tabelle «Mensch gegen KI» im Dashboard), jeder Lauf wird als Replay gespeichert (`replays/human/`).
Optionaler Zusatz: `train/learn_from_human.py` klont deine Runden, die schneller als die KI waren,
per Behaviour Cloning in die Policy, die danach normal weitertrainiert wird (`docs/viewer.md`).

## Mehr, länger und schneller trainieren

```bash
# länger: 3 Mio Schritte sind auf einem M-Series-Mac ~7 Minuten – für die besten Runden 20-50 Mio laufen lassen
python train/train_sb3.py --config train/configs/phase1_ppo.yaml --run-name phase1_long --total-timesteps 30000000 --n-envs 10 --stream

# jeden Config-Wert von der Kommandozeile überschreiben (--set key=value, beliebig oft)
python train/train_sb3.py --config train/configs/phase1_ppo.yaml --set ppo.learning_rate=1e-4 --set ppo.n_steps=2048 --set env.n_lidar=31

# weitertrainieren ab Checkpoint (auch nach Stunden / auf einem anderen Rechner)
python train/train_sb3.py --config train/configs/phase1_ppo.yaml --run-name phase1_long --resume runs/phase1_long/checkpoints/last.zip --stream

# Population Based Training: mehrere Agenten gleichzeitig, die Schlechten übernehmen Gewichte + Hyperparameter der Besten
python train/pbt.py --config train/configs/phase1_ppo.yaml --workers 4 --n-envs 3 --interval 250000 --total 5000000 --stream
```

- `n_envs` ≈ Anzahl CPU-Kerne; mehr bringt nichts mehr. Die Schritte/s stehen im Terminal und im Viewer-HUD.
- Mit `--stream` fährt das Kart nach dem Training mit dem fertigen Modell weiter, bis du Ctrl+C drückst.
- Alle Hyperparameter stehen in `train/configs/phase1_ppo.yaml` (Lernrate, Netzgrösse, Rollout-Länge, Reward-Gewichte, Episodenlänge …); Kopie anlegen = eigenes Experiment.
- PBT (`train/pbt.py`): jeder Worker ist ein eigener Prozess mit eigener Lernrate/Entropie/Clip/Gamma; nach jedem Intervall werden alle bewertet, die schlechtesten kopieren die besten und variieren die Hyperparameter (Jaderberg et al. 2017). Ergebnis in `runs/<name>/best.zip`, Verlauf in `pbt_log.csv`, Population im Viewer-HUD.

## 3D-Viewer, Video und Experimente

```bash
python scripts/serve_viewer.py                                   # Replays in 3D (mehrere gleichzeitig)
python -m kart_rl.live.server --policy runs/phase1_ppo/best.zip --open   # Modell live + Parameter-Regler
python scripts/make_video.py --run runs/phase1_ppo --grid --out docs/video/evolution_grid.mp4  # Anfang vs. Ende
python train/train_sb3.py --config train/configs/exp_sector_curriculum.yaml --stream   # Experiment: Episode = Sektor
python scripts/compare_runs.py                                   # Lernkurven aller Läufe + Tabelle
```

Alle Experimente (Sektor-Curriculum, Reward-Varianten, Lidar, Domain Randomization, SAC) sind in
`docs/experimente.md` beschrieben, inkl. Kurzrecherche, was bei Racing-RL üblich ist.

## Boxenstrategie (Phase 2, Prototyp)

Rennen mit einer Reifenmischung, streckenabhängigem Verschleiss und optionalem
Reifenwechsel: `python scripts/evaluate_strategy.py` erzeugt einen HTML-Vergleich
unter `runs/strategy_report/index.html` mit Rundenzeiten und Strategieergebnissen.
Der Boxenservice ist zunächst ein fester Zeitverlust an der Start-/Ziellinie.
Details und separates PPO-Strategietraining: [Boxenstrategie](docs/boxenstrategie.md).
Die Reward-Gewichte sind einstellbar; der Report erklärt Zeitkosten, Zielbonus,
Ausfallstrafe und das Fortschrittsfeedback. Trainingsläufe speichern Episodenmetriken.
`python scripts/compare_strategy_rewards.py` vergleicht drei Zeitstrafen mit
gleichen Trainingsbudgets und mehreren Seeds; Details stehen in der Dokumentation.
Für den Fahr-PPO aus Phase 1 (ohne Stopps): `python scripts/compare_driving_penalty.py`.
Versuchsbedingungen: [Fahrtraining mit Zeitstrafe](docs/fahrtraining_zeitstrafe.md).
Die weitere [Fahrer-Optimierung](docs/fahrer_optimierung.md) liefert eine separat
validierte Policy unter `runs/driver_validation_v1/winner/` und einen Ergebnisbericht.

## Projektstruktur

```
kart_rl/                 Python-Paket
  track.py               Strecke: Mittellinie, Ränder, Fortschritt, Raster, Lidar
  kart.py                Kart-Physik (Einspurmodell)
  path.py                gemeinsame Geometrie für geschlossene Linien
  raceline.py            Ideallinie (Minimum Curvature) + Geschwindigkeitsprofil (nur Vergleich)
  envs/lap_env.py        Phase 1: KartLap-v0 (Gymnasium)
  envs/strategy_env.py   Phase 2: KartStrategy-v0 (Boxenstopp-Entscheidung)
  envs/arcade_env.py     Arcade-Modus: KartArcade-v2 (Lenken, Gas, Drift, Boost)
  baselines/             geskripteter Referenzfahrer (Pure Pursuit)
  render/viewer2d.py     2D-Viewer (matplotlib)
  evaluation.py, agents.py   Auswertung, Laden von Modellen
  checkpoints.py         Modelle speichern und laden (auch über Python-Versionen hinweg)
  procs.py               Training und Server starten und stoppen (Mac, Linux, Windows)
  live/                  Websocket-Streaming (Training) und Live-Server mit Parameter-Panel
  game/                  Spiel-Modus: Tastatur gegen das Modell, Rundenzeiten, Replays, Demos
  dashboard/             Experiment-Dashboard (Webseite: Parameter, Start/Stop, Vergleich)
  multiuser.py           Portblock und CPU-Budget pro Person auf geteilten Rechnern
  data/                  Streckendaten (JSON + Maske), Ideallinie
viewer/                  3D-Viewer (Three.js, Browser); viewer/show/ = Präsentation
train/
  train_sb3.py           Training mit Stable-Baselines3 (PPO oder SAC), Curriculum, Streaming
  ppo_scratch.py         eigener PPO in PyTorch
  pbt.py                 Population Based Training
  train_strategy.py      Strategie-Agent für Boxenstopps (Phase 2)
  train_arcade.py        Policy für den Arcade-Modus
  learn_from_human.py    Zusatz: Behaviour Cloning aus eigenen Runden (Spiel-Modus)
  configs/*.yaml         Baseline und Experimente
scripts/                 evaluate.py, watch_training.py, play_baseline.py, serve_viewer.py, make_video.py, compare_runs.py,
                         evaluate_strategy.py, build_show.py, praesentation.sh u. a.
tools/                   extract_track.py (Bild → Strecke), compute_raceline.py
tests/                   pytest
docs/                    Dokumentation (Deutsch) und Bilder
assets/                  Streckenplan
runs/                    Trainingsläufe (Checkpoints/TensorBoard sind git-ignoriert, best.zip nicht)
```

## Dokumentation

- `docs/grundlagen.md` – **RL verstehen am Projekt**: MDP, Zustand, Aktion, Reward, Policy, PPO und die Formeln aus der Vorlesung (Q-Learning, Vorhersagefehler) – was, wie, wo im Code (zuerst lesen)
- `docs/strecke.md` – Streckenextraktion, Koordinatensystem, Datenformat
- `docs/simulation.md` – Kart-Modell, Beobachtung, Aktion, Reward, Episoden
- `docs/ideallinie.md` – berechnete Ideallinie als Vergleich
- `docs/viewer.md` – 3D-Viewer (Replay, Training live, Live-Server, Spiel-Modus), Experiment-Dashboard, Video
- `docs/experimente.md` – Stand der Technik und Experimentplan
- `docs/boxenstrategie.md` – Phase 2: Strategie-Agent für Boxenstopps
- `docs/fahrer_optimierung.md` und `docs/fahrtraining_zeitstrafe.md` – Fahr-Policy weiter optimieren, Ergebnisse und Grenzen
- `docs/arcade_multiplayer.md` – Arcade-Modus, Mehrspieler, KI-Rennen
- `docs/praesentation_skizze.md` – Aufbau der Präsentation, Folie für Folie
