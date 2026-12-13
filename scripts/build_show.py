"""Build the assets of the presentation page viewer/show/ in one pass.

- replays of 4 training checkpoints (learning progress), standing start, 2 laps
- replay of the best model with lidar rays (chapter 1 and 2)
- baseline replays (centreline, raceline) for comparison
- eval.csv of the run as JSON (learning curve) and a summary with lap times
- a copy of runs/strategy_report (phase 2 outlook)
- optional fallback GIF of the best lap (--gif)

Everything lands in viewer/show/, because the arcade HTTP server only serves viewer/ and kart_rl/data/.

    python scripts/build_show.py                      # run phase1_show, fallback phase1_v2
    python scripts/build_show.py --run phase1_show --steps 200000 1000000 5000000 30000000 --gif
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="phase1_show", help="run with checkpoints and eval.csv")
    ap.add_argument("--fallback-run", default="phase1_v2", help="eval.csv source if --run has none")
    ap.add_argument("--best", default="runs/phase1_v2/best.zip", help="model of chapter 1/2/4 (= KI race bot)")
    ap.add_argument("--steps", type=int, nargs="+", default=[200_000, 1_000_000, 5_000_000, 30_000_000])
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--gif", action="store_true", help="also write viewer/show/fallback.gif (slow)")
    args = ap.parse_args()

    (OUT / "replays").mkdir(parents=True, exist_ok=True)
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    summary = {"references": load_reference_lap_times(), "progress": [], "baselines": {}}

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
