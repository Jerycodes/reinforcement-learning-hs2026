# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Gruppenprojekt RL (HS 2026, Remote `Jerycodes/reinforcement-learning-hs2026`): Ein Go-Kart lernt die Strecke Race-Inn Roggwil (640 m) zu fahren. Phase 1 (`KartLap-v0`, schnellste Runde) ist fertig (Bestwert ca. 51 s), Phase 2 (Reifen, Boxenstopps) und 3 (Boost) sind geplant. Doku ist Deutsch (`docs/`), Code und Kommentare sind Englisch.

## Befehle

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[train,dev]"          # ohne ".[train]" scheitert tests/test_learn_from_human.py (braucht torch)
pytest -q                              # 37 Tests, ca. 10 s
pytest tests/test_lap_env.py::test_spaces_and_reset -q
ruff check .                           # line-length 110; Bestand ist nicht ruff-sauber (ca. 60 Meldungen)

python train/train_sb3.py --config train/configs/phase1_ppo.yaml [--stream] [--set ppo.learning_rate=1e-4] [--resume runs/<run>/checkpoints/last.zip]
python train/ppo_scratch.py --config train/configs/phase1_ppo.yaml      # eigener PPO, gleiche Config
python train/pbt.py --config train/configs/phase1_ppo.yaml --workers 4 --n-envs 3
python scripts/evaluate.py runs/phase1_ppo/best.zip [--render --follow | --replay replays/x.json | --gif out.gif]
python scripts/evaluate.py --baseline raceline --baseline centerline
python scripts/serve_viewer.py         # 3D-Viewer, http://localhost:8000/viewer/  (Live: ?live, WS-Port 8765)
python -m kart_rl.live.server --policy runs/phase1_ppo/best.zip --open
python -m kart_rl.dashboard            # Experiment-Dashboard, http://localhost:8080/
python -m kart_rl.game --policy runs/phase1_v2/best.zip --name <Name> --open   # Mensch gegen KI
```

Alle Skripte laufen aus dem Repo-Root (`runs/`, `viewer/`, `train.ppo_scratch` werden relativ dazu gefunden).

## Architektur

- **Simulationskern** (`kart_rl/`): `path.ClosedPath` (Geometrie geschlossener Linien) ist Basis von `track.Track` (1-m-Samples, Raster 0/1/2 = neben Strecke/Strecke/Boxengasse, Distanzraster, Lidar) und `raceline.RaceLine`. `kart.Kart` ist ein Einspurmodell mit Reifensättigung; Parameter in `KartParams` (Dataclass, `from_dict`).
- **Env** (`kart_rl/envs/lap_env.py`): `KartLapEnv` + `LapEnvConfig`. Die Config-Dataclass ist die einzige Quelle für Env-Parameter: der `env:`-Block der YAML wird per `LapEnvConfig.from_dict` geladen und wirft bei unbekannten Keys. Neue Env-Optionen also immer als Dataclass-Feld anlegen. Kart-Overrides laufen über `env.kart`, Domain Randomization über `env.domain_randomization` (setzt `KartParams`-Felder pro Episode). Die Beobachtungsdimension hängt von `n_lidar` und `lookahead` ab (`obs_names` parallel pflegen), deshalb sind Modelle mit anderer Lidar-Zahl nicht austauschbar. `set_config` ändert Werte zur Laufzeit (vom Curriculum-Callback via `env_method` genutzt).
- **Bandenregel**: Standard `wall_check: body`, also die ganze Kart-Kontur (8 Punkte) muss auf der Strecke bleiben, Kontakt kostet `reward_off_track` und beendet die Episode. Ältere Läufe (`phase1_ppo`, `phase1_long` usw.) entstanden mit der alten Mittelpunkt-Regel, ihre Rundenzeiten sind nicht direkt vergleichbar.
- **Designentscheid**: Der Agent bekommt keine Ideallinie. Reward = Fortschritt entlang der Mittellinie. `RaceLine` und `baselines/pure_pursuit.py` dienen nur als Vergleich (Referenzzeiten: Mittellinie 71.6 s, Ideallinie 54.6 s, Optimum ca. 49.6 s). Ideallinie als Feature/Reward einzubauen, widerspricht dem Projektziel.
- **Training** (`train/`): Eine YAML-Config (`train/configs/`) treibt `train_sb3.py` (PPO oder SAC über `algo:`), `ppo_scratch.py` und `pbt.py`. `--set a.b=c` überschreibt beliebige Keys (YAML-geparst). `curriculum:` = Liste `{at: steps, <env-key>: wert}`. Beobachtungen sind in der Env vornormiert, `VecNormalize` normiert nur Rewards. Bestes Modell wird nach Rundenzeit aus stehendem Start gewählt (`evaluation.evaluate_lap_time`), nicht nach Return.
- **Run-Verzeichnis** `runs/<run_name>/`: `config.yaml`, `eval.csv`, `best.zip` (+ `best_vecnormalize.pkl`) sind versioniert, `checkpoints/` und `tensorboard/` git-ignoriert.
- **Modelle laden**: `kart_rl.agents.load_policy` macht aus SB3-`.zip` (lädt aktuell nur als PPO) oder Scratch-`.pt` eine `obs -> action`-Funktion; `baseline_policy("raceline"|"centerline")` liefert geskriptete Fahrer mit `bind(env)`. Alle Auswerte-/Viewer-Skripte gehen über diese Schicht.
- **Live/Viewer**: `kart_rl/live/stream.py` (`StateStreamer`, WebSocket in Hintergrundthread; `Showcase` fährt eine Kopie der Policy deterministisch, Gewichte werden pro Rollout synchronisiert, da SB3-Policies nicht thread-sicher sind). `live/server.py` hat ein eigenes JSON-Protokoll (im Modul-Docstring) inkl. Parameter-Panel. `viewer/index.html` ist Three.js aus `viewer/vendor/` (kein CDN, kein Build).
- **Dashboard** (`kart_rl/dashboard/`): Web-UI, schreibt `train/configs/<name>.yaml` und startet Trainings als eigene Prozesse, liest alle `runs/*`. **Spiel-Modus** (`kart_rl/game/`): Tastatur statt Policy, gleiche Env, Modell als Geist; Runden nach `runs/human/laps.csv`, Replays nach `replays/human/`. `train/learn_from_human.py` klont schnellere menschliche Runden per Behaviour Cloning in eine Policy.
- **Streckendaten** (`kart_rl/data/`): erzeugt von `tools/extract_track.py` (aus `assets/track_map.png`, braucht `.[tools]`) und `tools/compute_raceline.py`. Nicht von Hand editieren; nach Änderungen Tests laufen lassen (z. B. Ideallinie liegt innerhalb der Strecke).

Für RL-Konzepte am Code zuerst `docs/grundlagen.md`, für Beobachtung/Reward `docs/simulation.md`, für Experimente `docs/experimente.md`.
