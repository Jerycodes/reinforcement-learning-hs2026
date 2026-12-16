"""Solo training on the same track, with the same tick and finish rules as a room.

``ArcadeEnvConfig`` is the single source of the env parameters (like ``LapEnvConfig``):
the ``env:`` block of a training YAML is loaded with ``ArcadeEnvConfig.from_dict``.
The defaults reproduce the original arcade env (standing start, 3 laps, barrier = obstacle).
The phase-1 recipe (random flying starts, barrier contact ends the episode) is switched on
in ``train/configs/arcade_v2.yaml``.

Observation = 30 track/kart values + 8 arcade values + ``opponent_slots`` x 4 opponent values.
The opponent slots stay empty in solo training, so the same network can later be
fine-tuned in a multi-kart room without changing the observation size.
"""

import json
from dataclasses import asdict, dataclass
from zipfile import ZipFile

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..game.race import CARS, RULES, TYRES, RaceRoom, advance_field

OPPONENT_RANGE = 30.0  # [m] along the track; karts further away leave their slot empty
OPPONENT_VALUES = 4  # gap, lateral offset, speed difference, present
BASE_OBS = 38


@dataclass
class ArcadeEnvConfig:
    laps: int = 3                      # laps until the finish (ends the episode)
    max_time: float = 600.0            # [s] -> truncation
    random_start: bool = False         # random position and speed on the track instead of the start line
    start_speed_max: float = 8.0       # [m/s] for random starts
    off_track_mode: str = "penalty"    # "penalty": barrier = obstacle | "terminate": contact ends the episode
    reward_off_track: float = -1.0     # per step of contact (penalty) or once (terminate)
    reward_time: float = 0.2           # penalty per simulated second
    reward_finish: float = 10.0        # bonus for crossing the finish
    reward_steer_change: float = 0.0   # weight on (delta steering command)^2
    stuck_time: float = 0.0            # > 0: this long below 0.5 m/s ends the episode like a barrier contact
    opponent_slots: int = 3            # nearest karts in the observation (0 = original 38 values)
    car: str = ""                      # fixed kart ("" = random per episode)
    tyre: str = ""                     # fixed tyre ("" = random per episode)

    @classmethod
    def from_dict(cls, d: dict | None) -> "ArcadeEnvConfig":
        c = cls()
        for k, v in (d or {}).items():
            if not hasattr(c, k):
                raise KeyError(f"unknown arcade env config key '{k}'")
            setattr(c, k, v)
        if c.off_track_mode not in ("penalty", "terminate"):
            raise ValueError(f"off_track_mode must be 'penalty' or 'terminate', got '{c.off_track_mode}'")
        return c

    def to_dict(self) -> dict:
        return asdict(self)


def opponent_features(player, opponents, slots):
    """Nearest ``slots`` rivals by distance along the track; empty slots are zeros (present = 0)."""
    out = np.zeros((slots, OPPONENT_VALUES), dtype=np.float32)
    if not slots:
        return out.ravel()
    env = player.racer.env
    length = env.track.length
    near = []
    for rival in opponents:
        if rival is player or rival.waiting or rival.finish_time is not None:
            continue
        other = rival.racer.env
        gap = (other.s - env.s + length / 2) % length - length / 2  # + = ahead
        if abs(gap) <= OPPONENT_RANGE:
            near.append((abs(gap), gap, other.lateral - env.lateral, other.kart.vx - env.kart.vx))
    for i, (_, gap, lateral, dv) in enumerate(sorted(near)[:slots]):
        out[i] = (gap / OPPONENT_RANGE, lateral / 3.0, dv / 10.0, 1.0)
    return out.ravel()


def observation(player, opponents=(), slots=0):
    kart = player.racer.env.kart
    extras = [
        player.energy / 100,
        player.drift_charge / 1.6,
        player.mini_boost / 1.2,
        kart.accel / 14,
        kart.limit / 24,
        kart.handling,
        kart.grip,
        kart.drive,
    ]
    return np.concatenate((player.racer.obs, extras, opponent_features(player, opponents, slots))).astype(
        np.float32
    )


class ArcadeEnv(gym.Env):
    def __init__(self, config=None, *, laps=None, legacy=False, previous=False):
        self.cfg = config if isinstance(config, ArcadeEnvConfig) else ArcadeEnvConfig.from_dict(config)
        if laps is not None:
            self.cfg.laps = laps
        self.room = RaceRoom(self.cfg.laps, legacy=legacy, previous=previous)
        self.player = self.room.join()
        self.observation_space = spaces.Box(-10, 10, shape=self._observe().shape, dtype=np.float32)
        self.action_space = spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
        self.prev_steer = 0.0
        self.stuck = 0.0
        self.elapsed = 0.0

    def _observe(self):
        return observation(self.player, self.room.players.values(), self.cfg.opponent_slots)

    def set_config(self, key, value):
        """Change a config value at runtime (used by the curriculum callback)."""
        if not hasattr(self.cfg, key):
            raise KeyError(key)
        setattr(self.cfg, key, value)
        if key == "laps":
            self.room.laps = value

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        kart = self.player.racer.env.kart
        kart.configure(
            options.get("car", self.cfg.car or self.np_random.choice(list(CARS))),
            options.get("tyre", self.cfg.tyre or self.np_random.choice(list(TYRES))),
        )
        self.player.reset()
        if options.get("random_start", self.cfg.random_start):
            self._random_start()
        self.elapsed = 0.0
        self.prev_steer = 0.0
        self.stuck = 0.0
        return self._observe(), {}

    def _random_start(self):
        """Flying start anywhere on the lap, like the phase-1 training; laps count from the next line crossing."""
        env = self.player.racer.env
        track, kart = env.track, env.kart
        s0 = float(self.np_random.uniform(0.0, track.length))
        room = track.width_at(s0) / 2 - env.cfg.off_track_margin - kart.p.width / 2
        lateral = float(self.np_random.uniform(-0.3, 0.3)) * max(room, 0.0)
        x, y, yaw = track.start_pose(s0, lateral)
        kart.reset(x, y, yaw + float(self.np_random.uniform(-0.15, 0.15)),
                   float(self.np_random.uniform(0.0, self.cfg.start_speed_max)))
        env.s, env.lateral, env.idx = track.localize(x, y)
        env.total_progress = env.max_progress = 0.0
        # gate 0 = the start line: crossing it opens the first counted lap
        self.player.next_gate = 0
        self.player.racer.obs = env._observe()

    def step(self, action):
        cfg = self.cfg
        env = self.player.racer.env
        previous = env.total_progress
        self.elapsed += self.room.dt
        controls = np.clip(action, -1, 1)
        before_line = self.player.next_gate == 0
        if self.room.legacy:
            self.player.step(self.room.dt, self.room.laps, self.elapsed, controls)
        else:
            advance_field([self.player], [controls], self.room.dt, self.room.laps, self.elapsed)
        if before_line and self.player.next_gate == 1:
            # flying start: the first counted lap starts at the line, not at the episode start
            self.player.last_lap_at = env.t
        finished = self.player.finish_time is not None
        wall = bool(env.off_track)
        self.stuck = self.stuck + self.room.dt if env.kart.speed < 0.5 else 0.0
        stuck = cfg.stuck_time > 0 and self.stuck >= cfg.stuck_time
        crashed = (wall and cfg.off_track_mode == "terminate") or stuck
        reward = (
            env.total_progress - previous
            - self.room.dt * cfg.reward_time
            + cfg.reward_off_track * float(wall or stuck)
            - cfg.reward_steer_change * float(controls[0] - self.prev_steer) ** 2
            + cfg.reward_finish * finished
        )
        self.prev_steer = float(controls[0])
        terminated = finished or crashed
        done = "finish" if finished else "stuck" if stuck else "off_track" if crashed else ""
        return (
            self._observe(),
            float(reward),
            terminated,
            self.elapsed >= cfg.max_time and not terminated,
            {
                "progress": env.total_progress,
                "wall_contact": wall,
                "laps": len(self.player.laps),
                "lap_times": list(self.player.laps),
                "episode_done": done or ("time" if self.elapsed >= cfg.max_time else ""),
            },
        )

    def close(self):
        self.player.racer.env.close()


def evaluate_arcade_lap(policy, env_config=None, laps=2, max_time=None, car="Club", tyre="Standard"):
    """Standing start at the line on a fixed setup, ``laps`` laps deterministically (like ``evaluate_lap_time``)."""
    from ..evaluation import EvalResult

    cfg = ArcadeEnvConfig.from_dict(env_config if isinstance(env_config, dict) else None)
    if isinstance(env_config, ArcadeEnvConfig):
        cfg = ArcadeEnvConfig.from_dict(env_config.to_dict())
    cfg.random_start, cfg.laps = False, laps
    cfg.max_time = max_time or 90.0 * laps
    env = ArcadeEnv(cfg)
    obs, _ = env.reset(seed=0, options={"car": car, "tyre": tyre})
    res = EvalResult()
    done, info = False, {}
    while not done:
        obs, reward, term, trunc, info = env.step(policy(obs))
        res.total_reward += reward
        res.steps += 1
        done = term or trunc
    res.lap_times = info["lap_times"]
    res.episode_done = info["episode_done"]
    res.distance = info["progress"]
    env.close()
    return res


def load_arcade_policy(path):
    """SB3 arcade model -> ``(player, opponents) -> action``; accepts 38 + 4·k observation values."""
    # Inspect metadata before loading any serialized policy objects.
    with ZipFile(path) as archive:
        metadata = json.loads(archive.read("data"))
    shape = metadata.get("observation_space", {}).get("_shape") or [0]
    extra = shape[0] - BASE_OBS
    if (
        metadata.get("arcade_rules") != RULES
        or len(shape) != 1
        or extra < 0
        or extra % OPPONENT_VALUES
        or metadata.get("action_space", {}).get("_shape") != [4]
    ):
        raise ValueError(
            "Inkompatibles Modell: KartArcade-v2 mit 38 (+4 je Gegner) Beobachtungen und 4 Aktionen erforderlich."
        )
    from ..checkpoints import load_ppo_for_inference

    model = load_ppo_for_inference(path)  # works across Python versions
    slots = extra // OPPONENT_VALUES
    return lambda player, opponents=(): model.predict(observation(player, opponents, slots), deterministic=True)[0]
