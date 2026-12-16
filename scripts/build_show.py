"""Build the assets of the presentation page viewer/show/ in one pass.

- replays of 4 training checkpoints (learning progress), standing start, 2 laps
- replay of the best model with lidar rays (chapter 1 and 2)
- baseline replays (centreline, raceline) for comparison
- eval.csv of the run as JSON (learning curve) and a summary with lap times
- a copy of runs/strategy_report (phase 2 outlook)
- arcade-bot chapter: eval.csv of arcade_v2, arcade_v2_multi, arcade_v2_multi2 and rule-bot laps (data/arcade.json)
- fastest recorded keyboard lap of a human plus the KI ghost of that session (physics chapter)
- one flying lap of each bot side by side: phase-1 policy (from replays/best.json) and arcade policy
- optional fallback GIF of the best lap (--gif)

Everything lands in viewer/show/, because the arcade HTTP server only serves viewer/ and kart_rl/data/.

    python scripts/build_show.py                      # run phase1_show, fallback phase1_v2
    python scripts/build_show.py --run phase1_show --steps 200000 1000000 5000000 30000000 --gif
    python scripts/build_show.py --arcade-only        # only data/arcade.json and the human replays (seconds)
"""

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kart_rl.agents import baseline_policy, load_policy
from kart_rl.envs import KartLapEnv, LapEnvConfig
from kart_rl.evaluation import load_reference_lap_times, run_episode, save_replay

OUT = ROOT / "viewer/show"


def drive(policy, laps=2, lidar=False):
    """Standing start at the line, deterministic; returns (result, lidar dict or None)."""
    env = KartLapEnv(LapEnvConfig(laps=laps, random_start=False, max_time=90.0 * laps), record=True)
    rays = []
    res = run_episode(env, policy, frame_callback=(lambda e: rays.append(e.lidar_dist.round(2).tolist())) if lidar else None)
    extra = None
    if lidar:
        n = len(res.trajectory.get("t", []))
        rays = [rays[0]] * max(0, n - len(rays)) + rays[-n:]  # align with the recorded steps
        extra = {"angles": [round(float(a), 3) for a in env.lidar_angles], "dist": rays}
    env.close()
    return res, extra


def write_replay(path, res, name, lidar=None):
    save_replay(path, res.trajectory, meta={"policy": name, "lap_times": res.lap_times,
                                            "episode_done": res.episode_done, "track": "Race-Inn Roggwil"})
    if lidar:
        data = json.loads(path.read_text())
        data["lidar"] = lidar
        path.write_text(json.dumps(data, separators=(",", ":")))


def checkpoints(run):
    found = {}
    for f in (ROOT / "runs" / run / "checkpoints").glob("step_*_steps.zip"):
        m = re.fullmatch(r"step_(\d+)_steps", f.stem)
        if m:
            found[int(m.group(1))] = f
    return dict(sorted(found.items()))


def nearest(found, target):
    return min(found, key=lambda s: (abs(s - target), -s))


def num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else round(x, 2)


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def rule_bot_laps():
    """Isolated 3-lap run per rule-bot level (same loop as scripts/benchmark_arcade.py)."""
    from kart_rl.game.race import BOT_LEVELS, RaceRoom, advance_field, rule_action
    out = {}
    for level in BOT_LEVELS:
        room = RaceRoom()
        player = room.join()
        player.level = level
        for step in range(18000):
            advance_field([player], [rule_action(player)], room.dt, 3, (step + 1) * room.dt)
            if player.finish_time is not None:
                break
        laps = [round(t, 2) for t in player.laps]
        out[level] = {"laps": laps, "best_flying": min(laps[1:]) if len(laps) > 1 else None,
                      "finished": player.finish_time is not None}
        room.leave(player.id)
    return out, round(RaceRoom().dt, 5)


def arcade_data():
    """Arcade-bot chapter: eval.csv of stage 1 (solo) and both multi-agent attempts, plus rule-bot laps."""
    import yaml
    track = json.loads((ROOT / "kart_rl/data/roggwil_arcade.json").read_text())
    c = track["centerline"]
    length = sum(math.dist(c[i], c[(i + 1) % len(c)]) for i in range(len(c)))  # closed centreline
    bots, dt = rule_bot_laps()
    data = {"track": {"name": track["name"], "length_m": round(length, 1), "hz": round(1 / dt)}, "rule_bots": bots}
    runs = {"solo": "arcade_v2", "multi1": "arcade_v2_multi", "multi2": "arcade_v2_multi2"}
    for key, run in runs.items():
        path = ROOT / "runs" / run / "eval.csv"
        if not path.exists():
            print(f"warning: {path} missing, chapter arcade stays partly empty")
            continue
        cfg = yaml.safe_load((ROOT / "runs" / run / "config.yaml").read_text())
        meta = {"run": run, "total_timesteps": cfg.get("total_timesteps"),
                "learning_rate": (cfg.get("ppo") or {}).get("learning_rate")}
        if key == "solo":
            rows = [{"steps": int(r["timesteps"]), "wall_s": num(r["wall_s"]), "done": r["episode_done"],
                     "standing": num(r["standing_lap"]), "flying": num(r["best_flying_lap"]),
                     "distance": num(r["distance_m"])} for r in read_csv(path)]
        else:
            env = cfg.get("env") or {}
            meta.update({k: env.get(k) for k in ("rooms", "learners", "opponents", "opponent_mix", "window",
                                                 "reward_contact", "reward_contact_fault", "contact_per_incident")})
            rows = [{"steps": int(r["timesteps"]), "wall_s": num(r["wall_s"]), "level": r["level"],
                     "opponents": int(r["opponents"]) if r.get("opponents") else None,
                     "place": int(r["place"]) if r["place"] else None, "finish_time": num(r["finish_time"]),
                     "contacts": int(r["contacts"]), "faults": int(r["faults"]),
                     "solo_flying": num(r["solo_flying_lap"])} for r in read_csv(path)]
        data[key] = {**meta, "rows": rows}
        print(f"arcade {key}: runs/{run} ({len(rows)} rows)")
    (OUT / "data/arcade.json").write_text(json.dumps(data))
    print(f"wrote {OUT / 'data/arcade.json'}, rule bots {({k: v['best_flying'] for k, v in bots.items()})}")


def flying_lap(trajectory):
    """Only the second (flying) lap of a 2-lap trajectory, time starting at 0."""
    idx = [i for i, lap in enumerate(trajectory["lap"]) if lap == 1]
    if not idx:
        return trajectory
    a, b = idx[0], idx[-1] + 1
    t0 = trajectory["t"][a]
    out = {k: v[a:b] for k, v in trajectory.items()}
    out["t"] = [round(t - t0, 3) for t in out["t"]]
    return out


def bot_laps(arcade_model="runs/arcade_v2/best.zip"):
    """One flying lap per bot for the side-by-side slide: phase-1 policy and arcade policy."""
    import yaml

    from kart_rl.envs.arcade_env import ArcadeEnv, ArcadeEnvConfig

    best = OUT / "replays/best.json"
    if best.exists():
        data = json.loads(best.read_text())
        save_replay(OUT / "replays/lap_original.json", flying_lap(data["trajectory"]),
                    meta={**data["meta"], "lap_times": data["meta"]["lap_times"][1:]})
    model = ROOT / arcade_model
    if not model.exists():
        print(f"warning: {arcade_model} missing, no arcade lap")
        return
    cfg = yaml.safe_load((model.parent / "config.yaml").read_text())["env"]
    cfg.update(random_start=False, laps=2, car="Club", tyre="Standard", max_time=200.0)
    env = ArcadeEnv(ArcadeEnvConfig.from_dict(cfg))
    policy = load_policy(str(model))
    obs, _ = env.reset(seed=0)
    racer_env = env.player.racer.env
    racer_env.record, racer_env.trajectory = True, []
    done, info = False, {}
    while not done:
        obs, _, term, trunc, info = env.step(policy(obs))
        done = term or trunc
    save_replay(OUT / "replays/lap_arcade.json", flying_lap(racer_env.get_trajectory()),
                meta={"policy": model.parent.name, "lap_times": info.get("lap_times", [])[1:],
                      "episode_done": info.get("episode_done"), "track": "Roggwil Arcade"})
    env.close()
    print(f"bot laps: arcade {info.get('lap_times')}")


def human_replays():
    """Copy the session of the fastest human keyboard lap (runs/human/laps.csv) and its KI ghost."""
    laps = ROOT / "runs/human/laps.csv"
    if not laps.exists():
        print("warning: runs/human/laps.csv missing, physics chapter without human replay")
        return None
    best = min(read_csv(laps), key=lambda r: float(r["lap_time_s"]))
    src = ROOT / "replays/human"
    files = {"du": src / f"{best['driver']}_{best['run']}_du.json", "ki": src / f"{best['driver']}_{best['run']}_KI.json"}
    if not all(f.exists() for f in files.values()):
        print(f"warning: replays of human run {best['run']} missing")
        return None
    for name, f in files.items():
        shutil.copy2(f, OUT / f"replays/human_{name}.json")
    valid = [r for r in read_csv(laps) if r["valid"] == "1"]
    info = {"laps": sum(1 for _ in read_csv(laps)), "valid": len(valid),
            "best": float(best["lap_time_s"]), "best_valid": best["valid"] == "1"}
    print(f"human replay: {best['driver']} {best['run']} ({info})")
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="phase1_show", help="run with checkpoints and eval.csv")
    ap.add_argument("--fallback-run", default="phase1_v2", help="eval.csv source if --run has none")
    ap.add_argument("--best", default="runs/phase1_v2/best.zip", help="model of chapter 1/2/4 (= KI race bot)")
    ap.add_argument("--steps", type=int, nargs="+", default=[200_000, 1_000_000, 5_000_000, 30_000_000])
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--gif", action="store_true", help="also write viewer/show/fallback.gif (slow)")
    ap.add_argument("--arcade-only", action="store_true", help="only rebuild data/arcade.json")
    args = ap.parse_args()

    (OUT / "replays").mkdir(parents=True, exist_ok=True)
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    arcade_data()
    human = human_replays()
    if args.arcade_only:
        bot_laps()
        if human and (OUT / "data/summary.json").exists():
            summary = json.loads((OUT / "data/summary.json").read_text())
            summary["human"] = human
            (OUT / "data/summary.json").write_text(json.dumps(summary, indent=1))
        return
    summary = {"references": load_reference_lap_times(), "progress": [], "baselines": {}, "human": human}

    # learning progress: replays of checkpoints
    found = checkpoints(args.run)
    if not found:
        print(f"warning: no checkpoints in runs/{args.run}/checkpoints, skipping progress replays")
    used = []
    for old in (OUT / "replays").glob("step_*.json"):
        old.unlink()
    for target in args.steps:
        if not found:
            break
        step = nearest(found, target)
        if step in used:
            continue
        used.append(step)
        res, _ = drive(load_policy(found[step]), args.laps)
        path = OUT / "replays" / f"step_{step}.json"
        write_replay(path, res, f"{args.run} @ {step:,} Schritte")
        laps = [round(t, 2) for t in res.lap_times]
        summary["progress"].append({"target": target, "step": step, "file": f"replays/{path.name}",
                                    "lap_times": laps, "episode_done": res.episode_done,
                                    "distance": round(res.distance, 1), "duration": res.trajectory["t"][-1]})
        print(f"step {step:>10,}: {res.episode_done:10s} laps {laps} distance {res.distance:.0f} m")

    # best model with lidar
    res, lidar = drive(load_policy(ROOT / args.best), args.laps, lidar=True)
    write_replay(OUT / "replays/best.json", res, Path(args.best).parent.name, lidar)
    bot_laps()
    summary["best"] = {"model": args.best, "lap_times": [round(t, 2) for t in res.lap_times],
                       "best_flying": round(min(res.lap_times[1:] or res.lap_times or [math.nan]), 2)}
    print(f"best {args.best}: laps {summary['best']['lap_times']}")

    for name in ("centerline", "raceline"):
        res, _ = drive(baseline_policy(name), args.laps)
        write_replay(OUT / f"replays/baseline_{name}.json", res, name)
        summary["baselines"][name] = [round(t, 2) for t in res.lap_times]
        print(f"baseline {name}: laps {summary['baselines'][name]}")

    # learning curve from eval.csv
    for run in (args.run, args.fallback_run):
        path = ROOT / "runs" / run / "eval.csv"
        if path.exists():
            with path.open() as f:
                rows = [{"steps": int(r["timesteps"]), "standing": num(r["standing_lap"]),
                         "flying": num(r["best_flying_lap"]), "done": r["episode_done"],
                         "distance": num(r["distance_m"])} for r in csv.DictReader(f)]
            (OUT / "data/eval.json").write_text(json.dumps({"run": run, "rows": rows}))
            summary["curve_run"] = run
            print(f"eval.json from runs/{run} ({len(rows)} rows)")
            break

    # phase 2 outlook: the strategy report must live under viewer/ to be served by the arcade server
    report = ROOT / "runs/strategy_report"
    if report.exists():
        (OUT / "strategy").mkdir(exist_ok=True)
        for f in ("index.html", "results.json", "laps.csv"):
            if (report / f).exists():
                shutil.copy2(report / f, OUT / "strategy" / f)
        summary["strategy_report"] = "strategy/index.html"

    (OUT / "data/summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {OUT / 'data/summary.json'}")

    if args.gif:
        subprocess.run([sys.executable, str(ROOT / "scripts/evaluate.py"), str(ROOT / args.best), "--laps", "1",
                        "--follow", "--gif", str(OUT / "fallback.gif")], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
