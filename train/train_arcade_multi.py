#!/usr/bin/env python3
"""Stage 2 of the arcade bot: fine-tune the solo policy with several karts per room.

    python train/train_arcade_multi.py --config train/configs/arcade_v2_multi.yaml
    python train/train_arcade_multi.py --config ... --set env.rooms=8 --total-timesteps 2000000

Starts from the stage-1 model (``init``, e.g. runs/arcade_v2/best.zip, 50 observations) and
trains with ``ArcadeMultiVecEnv``: learners share one policy, opponents are rule bots and
frozen snapshots of the policy itself (refreshed every ``snapshot_every`` steps).

Outputs in runs/<run_name>/: config.yaml, eval.csv (one row per evaluation race from the last
grid place, every ``eval_levels`` x ``eval_opponents`` combination, plus the solo lap), best.zip
(best summed race score over all those races, ramming counts against it), checkpoints/.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kart_rl.envs.arcade_env import evaluate_arcade_lap
from kart_rl.envs.arcade_multi import ArcadeMultiVecEnv, evaluate_arcade_race
from kart_rl.game.race import RULES
from train.train_sb3 import ACTIVATIONS, apply_overrides

FAULT_SECONDS = 2.0   # one rammed contact (per incident) costs as much as two seconds in the ranking
PLACE_SECONDS = 30.0  # each place below the win costs as much as 30 seconds


def race_score(res: dict) -> float:
    time_s = res["finish_time"] if res["finish_time"] is not None else 1e4
    return (res["place"] - 1) * PLACE_SECONDS + time_s + FAULT_SECONDS * res["faults"]


class Snapshots(BaseCallback):
    """Freeze the current policy into the opponent pool every ``every`` steps."""

    def __init__(self, multi: ArcadeMultiVecEnv, every: int, keep: int):
        super().__init__()
        self.multi, self.every, self.keep = multi, every, keep
        self.next = every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next:
            self.next += self.every
            self.multi.add_snapshot(self.model.policy, self.keep)
        return True


class RaceEval(BaseCallback):
    def __init__(self, every: int, run_dir: Path, levels: list[str], opponents: list[int], slots: int):
        super().__init__()
        self.every, self.run_dir, self.levels, self.slots = every, run_dir, levels, slots
        self.opponents = opponents
        self.next = every
        self.best = float("inf")
        self.csv_path = run_dir / "eval.csv"
        with open(self.csv_path, "w", newline="") as f:
            csv.writer(f).writerow(["timesteps", "wall_s", "level", "opponents", "place", "finish_time", "contacts",
                                    "faults", "solo_flying_lap"])
        self.t0 = time.time()

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next:
            self.next += self.every
            self.evaluate()
        return True

    def evaluate(self):
        def policy(obs):
            return self.model.predict(obs, deterministic=True)[0]

        solo = evaluate_arcade_lap(policy, {"opponent_slots": self.slots}, laps=2).best_lap
        score, results = 0.0, []
        with open(self.csv_path, "a", newline="") as f:
            for level in self.levels:
                for n in self.opponents:
                    res = evaluate_arcade_race(policy, slots=self.slots, opponents=n, level=level)
                    results.append(res)
                    score += race_score(res)
                    fin = round(res["finish_time"], 2) if res["finish_time"] is not None else ""
                    csv.writer(f).writerow([self.num_timesteps, round(time.time() - self.t0, 1), level, n,
                                            res["place"], fin, res["contacts"], res["faults"],
                                            round(solo, 2) if solo else ""])
        times = [r["finish_time"] for r in results if r["finish_time"] is not None]
        print(f"[eval @ {self.num_timesteps:,}] {len(results)} races: wins {sum(r['place'] == 1 for r in results)}, "
              f"mean time {sum(times) / max(len(times), 1):.2f}, DNF {len(results) - len(times)}, "
              f"contacts {sum(r['contacts'] for r in results)} (faults {sum(r['faults'] for r in results)}), "
              f"solo lap {solo or float('nan'):.2f}, score {score:.1f}", flush=True)
        if score < self.best:
            self.best = score
            self.model.save(self.run_dir / "best.zip")
            print(f"    new best -> {self.run_dir / 'best.zip'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="train/configs/arcade_v2_multi.yaml")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--total-timesteps", type=int, default=None)
    ap.add_argument("--init", default=None, help="stage-1 model (overrides 'init' in the config)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.run_name:
        cfg["run_name"] = args.run_name
    if args.total_timesteps:
        cfg["total_timesteps"] = args.total_timesteps
    if args.init:
        cfg["init"] = args.init
    apply_overrides(cfg, args.set)
    torch.set_num_threads(int(cfg.get("torch_threads", 2)))
    run_dir = Path("runs") / cfg["run_name"]
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    multi = ArcadeMultiVecEnv(cfg.get("env", {}), seed=int(cfg.get("seed", 0)))
    vec = VecNormalize(VecMonitor(multi), norm_obs=False, norm_reward=True, gamma=float(cfg["ppo"]["gamma"]))
    p = cfg["ppo"]
    lr = float(p["learning_rate"])
    init = cfg.get("init")
    if init:
        model = PPO.load(
            init, env=vec, device="cpu",
            custom_objects={
                "learning_rate": lr, "lr_schedule": lambda _: lr,
                "n_steps": int(p["n_steps"]), "batch_size": int(p["batch_size"]), "n_epochs": int(p["n_epochs"]),
                "ent_coef": float(p["ent_coef"]), "gamma": float(p["gamma"]),
                "tensorboard_log": str(run_dir / "tensorboard"),
            },
        )
        print(f"stage 2 starts from {init} (trained {model.num_timesteps:,} steps solo)")
    else:
        policy_kwargs = dict(net_arch=dict(pi=list(p["hidden_sizes"]), vf=list(p["hidden_sizes"])),
                             activation_fn=ACTIVATIONS[p.get("activation", "tanh")],
                             log_std_init=float(p.get("log_std_init", 0.0)))
        model = PPO("MlpPolicy", vec, learning_rate=lr, n_steps=int(p["n_steps"]), batch_size=int(p["batch_size"]),
                    n_epochs=int(p["n_epochs"]), gamma=float(p["gamma"]), gae_lambda=float(p["gae_lambda"]),
                    clip_range=float(p["clip_range"]), ent_coef=float(p["ent_coef"]), vf_coef=float(p["vf_coef"]),
                    max_grad_norm=float(p["max_grad_norm"]), policy_kwargs=policy_kwargs, seed=int(cfg["seed"]),
                    tensorboard_log=str(run_dir / "tensorboard"), device="cpu")
    if model.observation_space.shape != multi.observation_space.shape:
        raise SystemExit(f"model expects {model.observation_space.shape} observations, the room gives "
                         f"{multi.observation_space.shape} (opponent_slots must match stage 1)")
    model.arcade_rules = RULES
    multi.add_snapshot(model.policy, int(cfg.get("snapshot_keep", 5)))

    slots = int(cfg.get("env", {}).get("opponent_slots", 3))
    eval_cb = RaceEval(int(cfg["eval_every"]), run_dir, list(cfg.get("eval_levels", ["Pro"])),
                       [int(n) for n in cfg.get("eval_opponents", [3])], slots)
    callbacks = [
        Snapshots(multi, int(cfg["snapshot_every"]), int(cfg.get("snapshot_keep", 5))),
        CheckpointCallback(save_freq=max(int(cfg["checkpoint_every"]) // multi.num_envs, 1),
                           save_path=str(run_dir / "checkpoints"), name_prefix="step"),
        eval_cb,
    ]
    eval_cb.model = model
    eval_cb.num_timesteps = 0
    eval_cb.evaluate()  # starting point = stage-1 model
    t0 = time.time()
    try:
        model.learn(total_timesteps=int(cfg["total_timesteps"]), callback=callbacks, reset_num_timesteps=True,
                    tb_log_name="ppo_multi")
    except KeyboardInterrupt:
        print("\ninterrupted - saving last model")
    model.save(run_dir / "checkpoints" / "last.zip")
    dt = time.time() - t0
    print(f"done: {model.num_timesteps:,} steps in {dt / 60:.1f} min ({model.num_timesteps / max(dt, 1):.0f} steps/s)")
    print(f"best: {run_dir / 'best.zip'}  (python -m kart_rl.game --arcade --arcade-policy {run_dir / 'best.zip'})")
    vec.close()


if __name__ == "__main__":
    main()
