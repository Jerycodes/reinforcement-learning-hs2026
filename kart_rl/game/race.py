"""Headless arcade race rules shared by network sessions and Gymnasium."""

import csv
import math
import random
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..kart import Kart, KartParams
from .collisions import resolve, swept_contact
from .driver import GAME_ENV, KeyboardDriver, Racer

ROOT = Path(__file__).resolve().parents[2]

RULES = "KartArcade-v2"
MODES = ("arcade", "ki")
KI_DT = 0.05  # training step of phase1 policies (20 Hz)
KI_TRACK = "race_inn_roggwil"
KI_KEYBOARD = (2.2, 8.0, 18)  # steer build-up, steer return, throttle rate for human players
BOT_LEVELS = {"Club": 0.76, "Sport": 0.90, "Pro": 1.0}
RL_LEVEL = "RL"  # bot level driven by the trained arcade PPO model (server --arcade-policy), not by rules
GATE_REACH = 10.0  # [m] most centreline travel per tick that still counts as crossing a lap gate

AVATARS = ("Fuchs", "Panda", "Luchs", "Drache")

COLORS = [0xFF5A36, 0x3FD0FF, 0xFFB000, 0x7CFF6B, 0xD36BFF, 0xFF7FBB, 0xFFFFFF, 0x41E4CB]


# acceleration (m/s²), top speed (m/s), steering multiplier
CARS = {"Club": (12, 22, 1), "Sprint": (14, 20, 1.08), "GT": (10, 24, 0.92)}
# corner grip, acceleration / rolling performance
TYRES = {"Standard": (1, 1), "Grip": (1.16, 0.92), "Speed": (0.89, 1.08)}


class ArcadeKart(Kart):
    """Kinematic handling for the game only; training physics stays unchanged."""

    def __init__(self, legacy=False, previous=False):
        self.modern = not (legacy or previous)
        super().__init__(
            KartParams(
                max_steer=0.6, steer_rate=10, length=1.9 if legacy else 1.55, width=1.4 if legacy else 1.02
            )
        )
        self.configure("Club", "Standard")
        self.drifting = False
        self.boosting = False

    def configure(self, car, tyre):
        self.car, self.tyre = car, tyre
        self.accel, self.limit, self.handling = CARS[car]
        self.grip, self.drive = TYRES[tyre]

    def step(self, steer_cmd, throttle_cmd, dt):
        steer = float(np.clip(steer_cmd, -1, 1))
        if self.modern:
            steer = 0.65 * steer + 0.35 * steer**3
        throttle = float(np.clip(throttle_cmd, -1, 1))
        x, y, yaw, vx, vy, _, _ = self.state
        acceleration = (
            ((self.accel + (8 if self.boosting else 0)) * self.drive) * throttle
            if throttle > 0
            else 22 * throttle
        )
        if abs(throttle) < 0.05:
            acceleration -= 3.5
        limit = self.limit + (6 if self.boosting else 0)
        vx = float(np.clip(vx + acceleration * dt, 0, max(limit, vx - 8 * dt)))
        yaw_rate = steer * 3.5 * self.handling * self.grip / (1 + vx / 18) * min(vx / 2.5, 1)
        if self.modern:
            yaw_rate = steer * 3.15 * self.handling * self.grip / (1 + vx / 15) * min(vx / 2.5, 1)
        if self.drifting:
            yaw_rate *= 1.2
        lateral_target = -steer * vx * 0.2 / self.grip if self.drifting else 0.0
        vy += (lateral_target - vy) * min(dt * (7 if self.drifting else 20), 1)
        yaw = (yaw + yaw_rate * dt + math.pi) % (2 * math.pi) - math.pi
        x += (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
        y += (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
        self.state[:] = (x, y, yaw, vx, vy, yaw_rate, steer * self.p.max_steer)
        self.last = {"ax": acceleration, "ay": vx * yaw_rate}


class TrainingKart(Kart):
    """Training physics (default KartParams) with the attributes the race rules expect.

    Car and tyre are only remembered for the paddock display; drift and boost do nothing.
    Human players get a calm keyboard response (KI_KEYBOARD) and a stability aid (``assist``);
    the physics stays identical to the policy's kart.
    """

    modern = True

    def __init__(self, arcade_input=False):
        super().__init__(KartParams())
        self.arcade_input = arcade_input  # humans: same soft-centre steering curve as ArcadeKart
        self.drifting = self.boosting = False
        self.configure("Club", "Standard")

    # Stability aid for keyboard players. It only shapes the input, the physics stays the policy's.
    # Tuned on held-key manoeuvres (no spin up to 17 m/s) without costing the raceline driver time.
    SLIP_OK = math.radians(4)  # body slip from which the aid steps in
    COUNTER_STEER = 2.0  # steering command per radian of slip, towards the slide
    STEER_FADE = 0.05  # rad of excess slip until the driver's own steering is fully faded out
    SLIDE_BRAKE = 0.15  # brake limit while sliding (rear-only brakes lock and swing the tail)

    def step(self, steer_cmd, throttle_cmd, dt):
        if self.arcade_input:
            steer_cmd, throttle_cmd = self.assist(steer_cmd, throttle_cmd)
        super().step(steer_cmd, throttle_cmd, dt)

    def assist(self, steer_cmd, throttle_cmd):
        """Rear-wheel drive, rear-only brakes: throttle or brake in a corner swings the tail out.

        Full steering and braking stay available; only once the kart slides, throttle is cut, the brake
        limited and the steering turned into the slide, like a stability control.
        """
        steer = float(np.clip(steer_cmd, -1, 1))
        throttle = float(np.clip(throttle_cmd, -1, 1))
        slip = math.atan2(self.vy, max(self.vx, 1.0))
        excess = abs(slip) - self.SLIP_OK
        if excess > 0:
            throttle = min(max(throttle, -self.SLIDE_BRAKE), 0.0)
            steer = steer * max(0.0, 1 - excess / self.STEER_FADE) + self.COUNTER_STEER * slip
        return float(np.clip(steer, -1, 1)), throttle

    def configure(self, car, tyre):
        self.car, self.tyre = car, tyre


@dataclass
class Player:
    id: str
    name: str
    color: int
    racer: Racer
    keyboard: KeyboardDriver = field(default_factory=lambda: KeyboardDriver(10, 15, 18))
    drift: bool = False
    boost: bool = False
    energy: float = 100.0
    drift_charge: float = 0.0
    mini_boost: float = 0.0
    last_input: float = field(default_factory=time.perf_counter)
    laps: list = field(default_factory=list)
    last_lap_at: float = 0.0
    finish_time: float | None = None
    penalty: float = 0.0
    waiting: bool = False
    ready: bool = False
    bot: bool = False
    avatar: str = "Fuchs"
    level: str = "Sport"
    passing_lane: float = 0.0
    best_flying: float | None = None
    lap_penalty: float = 0.0
    next_gate: int = 1
    contact_until: float = 0.0
    lap_origin: float = 0.0
    step_start_s: float = 0.0
    spectator: bool = False  # watch rooms: the host has no kart on the track

    def release(self):
        self.keyboard.release()
        self.drift = self.boost = False

    def reset(self):
        self.racer.reset()
        self.next_gate = 1
        self.contact_until = 0.0
        self.lap_origin = 0.0
        self.release()
        self.keyboard.steer = self.keyboard.throttle = 0.0
        self.energy, self.drift_charge, self.mini_boost = 100.0, 0.0, 0.0
        self.laps, self.last_lap_at, self.finish_time, self.penalty = [], 0.0, None, 0.0
        self.best_flying = None
        self.passing_lane = self.lap_penalty = 0.0
        self.waiting = False
        self.racer.env.kart.drifting = self.racer.env.kart.boosting = False

    def step(self, dt, race_laps, elapsed, controls=None, *, defer_laps=False):
        if self.waiting or self.finish_time is not None:
            return
        if time.perf_counter() - self.last_input > 1.0:
            self.release()
        if controls is None:
            action = self.keyboard.action(dt)
        else:
            action = controls[:2]
            self.drift, self.boost = controls[2] > 0, controls[3] > 0
        kart = self.racer.env.kart
        drifting = bool(self.drift and kart.speed > 4 and abs(action[0]) > 0.2)
        if drifting:
            self.drift_charge = min(1.6, self.drift_charge + dt)
        elif self.drift_charge:
            if self.drift_charge >= 0.7:
                self.mini_boost = 1.2
            self.drift_charge = 0.0
        self.mini_boost = max(0.0, self.mini_boost - dt)
        manual_boost = bool(self.boost and self.energy > 1 and action[1] > 0)
        self.energy = float(np.clip(self.energy + (-38 if manual_boost else 12) * dt, 0, 100))
        kart.drifting = drifting
        kart.boosting = bool((manual_boost or self.mini_boost > 0) and action[1] > 0)
        self.step_start_s = self.racer.env.s
        self.racer.step(action)
        if not defer_laps:
            self.score(race_laps, elapsed)

    def score(self, race_laps, elapsed):
        kart = self.racer.env.kart
        # Count net travelled distance, not repeated forward/backward crossings
        # of the start line. Respawn never gives progress.
        progress = self.racer.env.total_progress
        length = self.racer.env.track.length
        completed = progress >= (len(self.laps) + 1) * length
        if kart.modern:
            env = self.racer.env
            gate_s = self.next_gate % 4 * length / 4
            travel = (env.s - self.step_start_s) % length
            # Only the forward crossing in this physical tick can open the next gate.
            # On a tight inside line the centreline position runs far ahead of the kart (measured: 2.7 m
            # per tick at 27 m/s through gate 3), so allow GATE_REACH. Backward moves wrap to ~length and
            # jumps to a distant part of the track stay excluded; the lap also needs the net distance below.
            crossed = 0 < (gate_s - self.step_start_s) % length <= travel < GATE_REACH
            line_progress = progress - env.s
            completed = crossed and self.next_gate == 4 and line_progress - self.lap_origin >= length - 0.1
            if crossed:
                if self.next_gate == 0 or completed:
                    self.lap_origin = line_progress
                self.next_gate = 1 if self.next_gate == 4 else self.next_gate + 1
        if completed:
            self.laps.append(self.racer.env.t - self.last_lap_at)
            if len(self.laps) > 1 and self.penalty == self.lap_penalty:
                self.best_flying = min(self.best_flying or math.inf, self.laps[-1])
            self.lap_penalty = self.penalty
            self.last_lap_at = self.racer.env.t
        if len(self.laps) >= race_laps:
            self.finish_time = elapsed + self.penalty
            self.release()
            kart.boosting = kart.drifting = False

    def state(self):
        return {
            **self.racer.state(self.id),
            "name": self.name,
            "color": self.color,
            "avatar": self.avatar,
            "car": self.racer.env.kart.car,
            "tyre": self.racer.env.kart.tyre,
            "lap": len(self.laps),
            "boost": self.racer.env.kart.boosting,
            "parked": self.finish_time is not None,
            "length": self.racer.env.kart.p.length,
            "width": self.racer.env.kart.p.width,
            "contact": self.racer.env.t < self.contact_until,
            "drifting": self.racer.env.kart.drifting,
            "energy": round(self.energy, 1),
        }

    def hud(self):
        return {
            "id": self.id,
            "name": self.name,
            "color": self.color,
            "lap": len(self.laps),
            "progress": self.racer.env.total_progress,
            "energy": round(self.energy, 1),
            "drift_charge": round(self.drift_charge / 1.6, 2),
            "finish_time": self.finish_time,
            "level": self.level,
            "best_flying": self.best_flying,
            "best": min(self.laps) if self.laps else None,
            "penalty": self.penalty,
            "waiting": self.waiting,
            "ready": self.ready,
            "bot": self.bot,
            "avatar": self.avatar,
            "car": self.racer.env.kart.car,
            "tyre": self.racer.env.kart.tyre,
        }


class RaceRoom:
    def __init__(
        self, laps=3, max_players=5, results_path=None, *, legacy=False, previous=False, mode="arcade",
        ki_policy=None, rl_bots=False, watch=False,
    ):
        if mode not in MODES:
            raise ValueError("Unbekannter Modus.")
        self.mode = mode
        # Watch room: the host only spectates, one AI kart drives a single lap; R restarts it.
        self.watch = watch
        self.ki_policy = ki_policy  # obs -> (steer, throttle), only used in mode "ki"
        self.rl_bots = rl_bots and mode == "arcade"  # host may add RL_LEVEL bots (server has an arcade policy)
        self.previous = previous
        self.legacy = legacy
        self.laps, self.max_players = laps, (min(max_players, 3) if mode == "ki" else max_players)
        self.players = {}
        self.counter = 0
        self.host_id = None
        self.phase, self.elapsed, self.countdown = "lobby", 0.0, 0.0
        self.dt = KI_DT if mode == "ki" else 1 / 30
        self.race_id, self.saved = "", False
        self.aborted = False
        self.contacts = set()
        self.grid = []
        self.departed = []
        self.results = []
        self.results_path = Path(results_path) if results_path else ROOT / "runs/arcade/races.csv"

    def join(self, bot=False, profile=None, spectator=False):
        if len(self.players) >= self.max_players:
            raise ValueError("Die Lobby ist voll (kein freier Startplatz).")
        if profile is not None:
            if not isinstance(profile, dict):
                raise ValueError("Fahrerprofil fehlt.")
            name = profile.get("name")
            if (
                not isinstance(name, str)
                or not name.strip()
                or len(name) > 24
                or not all(c.isalnum() or c in " _-" for c in name)
            ):
                raise ValueError("Name: 1–24 Buchstaben, Ziffern, Leerzeichen, - oder _.")
            if any(p.name.casefold() == name.strip().casefold() for p in self.players.values()):
                raise ValueError("Dieser Fahrername ist schon vergeben.")
            if (
                profile.get("avatar") not in AVATARS
                or profile.get("car") not in tuple(CARS)
                or profile.get("tyre") not in tuple(TYRES)
            ):
                raise ValueError("Unbekannte Auswahl.")
        self.counter += 1
        pid = f"p{self.counter}"
        if self.mode == "ki":
            # Same env settings as the classic game mode, so racer.obs is the training observation.
            # Humans drive the same kart as the policy (equal pace), only their input is shaped like arcade.
            racer = Racer(pid, {**GAME_ENV, "track": KI_TRACK, "dt": self.dt})
            racer.env.record = False
            racer.env.kart = TrainingKart(arcade_input=not bot)
        else:
            track = "race_inn_roggwil" if self.legacy or self.previous else "roggwil_arcade"
            racer = Racer(pid, {**GAME_ENV, "track": track, "dt": self.dt, "wall_friction": 0.14})
            racer.env.record = False
            racer.env.kart = ArcadeKart(self.legacy, self.previous)
        player = Player(pid, f"Spieler {self.counter}", COLORS[(self.counter - 1) % len(COLORS)], racer)
        if self.mode == "ki":
            # Slower build-up, quick return: short taps give small corrections on the training kart.
            player.keyboard = KeyboardDriver(*KI_KEYBOARD)
        elif racer.env.kart.modern:
            player.keyboard = KeyboardDriver(3.0, 6.4, 18)
        player.reset()
        player.waiting = self.phase in ("countdown", "racing")
        player.bot = player.ready = bot
        if profile:
            player.name = profile["name"].strip()
            player.avatar = profile["avatar"]
            racer.env.kart.configure(profile["car"], profile["tyre"])
        if bot:
            player.avatar = random.choice(AVATARS)
            if self.mode == "ki":
                count = sum(p.bot for p in self.players.values())
                player.name = "KI (PPO)" if not count else f"KI (PPO) {count + 1}"
            else:
                player.name = f"Bot {self.counter}"
        while any(p.name.casefold() == player.name.casefold() for p in self.players.values()):
            player.name += "_"
        if spectator:
            player.spectator = player.waiting = player.ready = True
        self.players[pid] = player
        if self.host_id is None:
            self.host_id = pid
        return player

    def start_watch(self, bot_level):
        """Watch room: put the AI kart on the grid and start its lap right away."""
        bot = self.join(bot=True)
        bot.level = bot_level
        if self.mode == "arcade":
            bot.name = "KI (PPO)" if bot_level == RL_LEVEL else f"Regelbot {bot_level}"
        self.start(self.host_id)

    def leave(self, pid):
        player = self.players.pop(pid, None)
        if player:
            if self.phase in ("countdown", "racing") and not player.waiting:
                self.departed.append(player.hud())
            player.release()
            player.racer.env.close()
        if self.host_id == pid:
            self.host_id = next((p.id for p in self.players.values() if not p.bot), None)
        if not self.players:
            self.phase, self.elapsed, self.countdown = "lobby", 0.0, 0.0
            self.counter = 0

    def start(self, pid):
        if (
            pid != self.host_id
            or self.phase not in ("lobby", "finished")
            or not self.players
            or not all(p.ready for p in self.players.values())
        ):
            return False
        self.contacts.clear()
        self.departed.clear()
        self.results.clear()
        order = [p for p in self.players.values() if not p.spectator]
        random.shuffle(order)
        self.grid = []
        for index, player in enumerate(order):
            player.reset()
            env = player.racer.env
            # Signed distance upstream of the start gantry.
            grid = -8 - 3.8 * (index // 2) - 0.85 * (index % 2)
            lateral = 1.55 if index % 2 == 0 else -1.55
            x, y, yaw = env.track.start_pose(grid, lateral)
            self.grid.append(
                {"position": index + 1, "id": player.id, "name": player.name, "x": x, "y": y, "yaw": yaw}
            )
            env.kart.reset(x, y, yaw, 0)
            env.s, env.lateral, env.idx = env.track.localize(x, y)
            env.total_progress = env.max_progress = env.s - env.track.length
            player.next_gate = 0
            player.racer.obs = env._observe()
        self.phase, self.elapsed, self.countdown = "countdown", 0.0, 4.0 if self.watch else 7.0
        self.race_id, self.saved = uuid.uuid4().hex[:12], False
        self.aborted = False
        return True

    def handle(self, pid, message):
        if not isinstance(message, dict) or pid not in self.players:
            return
        player = self.players[pid]
        kind = message.get("type")
        if kind == "keys":
            keys = {key: message.get(key) is True for key in player.keyboard.keys}
            keys.update(axis_steer=message.get("axis_steer"), axis_throttle=message.get("axis_throttle"))
            player.keyboard.set_keys(keys)
            ki = self.mode == "ki"
            player.drift = not ki and message.get("drift") is True
            player.boost = not ki and message.get("boost") is True
            player.last_input = time.perf_counter()
        elif kind in ("set_name", "setup", "ready", "bot"):
            if self.phase not in ("lobby", "finished"):
                return "Auswahl erst vor dem nächsten Start möglich."
            if kind == "set_name" or (kind == "ready" and "name" in message):
                raw = message.get("name")
                name = (
                    "".join(c for c in raw if c.isalnum() or c in " _-")[:24].strip()
                    if isinstance(raw, str)
                    else ""
                )
                if not name or any(
                    p.id != pid and p.name.casefold() == name.casefold() for p in self.players.values()
                ):
                    return "Bitte einen freien Spielernamen wählen."
                player.name, player.ready = name, False
            if kind == "ready":
                player.ready = message.get("value") is True
            elif kind == "setup":
                car, tyre = message.get("car"), message.get("tyre")
                if car not in tuple(CARS) or tyre not in tuple(TYRES):
                    return "Unbekannte Auswahl."
                player.racer.env.kart.configure(car, tyre)
                player.ready = False
            elif kind == "bot" and pid == self.host_id:
                if message.get("add") is True:
                    if len(self.players) >= self.max_players:
                        return "Alle Startplätze sind belegt."
                    level = message.get("level", "Sport")
                    if level not in self.bot_levels():
                        return "Unbekannte Bot-Stufe."
                    self.join(bot=True).level = level
                else:
                    bots = [p.id for p in self.players.values() if p.bot]
                    if bots:
                        self.leave(bots[-1])
        elif kind == "control":
            action = message.get("action")
            if action == "start_race":
                self.start(pid)
            elif action == "restart" and self.watch and pid == self.host_id:
                self.phase = "finished"  # also mid-lap: start over without saving anything
                self.start(pid)
            elif action == "abort_race":
                if pid != self.host_id:
                    return "Nur der Host kann das Rennen abbrechen."
                if self.phase in ("countdown", "racing"):
                    # Unfinished karts count as DNF; an aborted race is not written to the results file.
                    self.aborted = True
                    self.finish(save=False)
            elif (
                action == "respawn"
                and self.phase == "racing"
                and not player.waiting
                and player.finish_time is None
            ):
                env = player.racer.env
                old = env.kart.state.copy()
                target = env.track.start_pose(env.s)
                env.kart.state[:3] = target
                occupied = any(
                    swept_contact(env.kart, p.racer.env.kart, env.kart.state, p.racer.env.kart.state)
                    for p in self.players.values()
                    if p is not player and not p.waiting and p.finish_time is None
                )
                env.kart.state[:] = old
                if occupied:
                    return "Rücksetzpunkt belegt."
                player.racer.respawn()
                player.release()
                player.keyboard.steer = player.keyboard.throttle = 0.0
                player.penalty += 3.0
                player.drift_charge = player.mini_boost = 0.0

    def tick(self, bot_policy=None):
        if self.phase == "countdown":
            self.countdown = max(0.0, self.countdown - self.dt)
            if self.countdown <= 1e-9:
                self.phase, self.countdown = "racing", 0.0
        elif self.phase == "racing":
            self.elapsed += self.dt
            active = [p for p in self.players.values() if not p.waiting]
            moving = [p for p in active if p.finish_time is None]
            if self.mode == "ki":
                actions = [ki_action(p, self.ki_policy) if p.bot else None for p in moving]
            else:
                actions = [
                    None if not p.bot
                    else bot_policy(p, moving) if bot_policy and p.level == RL_LEVEL
                    else rule_action(p, moving)
                    for p in moving
                ]
            advance_field(moving, actions, self.dt, self.laps, self.elapsed)
            if not active or all(p.finish_time is not None for p in active) or self.elapsed >= 600:
                self.finish()
        return self.message()

    def finish(self, save=True):
        self.phase, self.countdown = "finished", 0.0
        active = [p for p in self.players.values() if not p.waiting]
        self.results = self.ranked([p.hud() for p in active] + self.departed)
        if save and not self.watch:
            self.save_results()
        for player in self.players.values():
            player.release()
            player.ready = player.bot or player.spectator

    @staticmethod
    def ranked(board):
        board.sort(
            key=lambda p: (
                p["waiting"],
                p["finish_time"] is None,
                p["finish_time"] if p["finish_time"] is not None else -p["progress"],
            )
        )
        for i, row in enumerate(board):
            row["rank"] = i + 1
        return board

    def bot_levels(self) -> tuple:
        return tuple(BOT_LEVELS) + ((RL_LEVEL,) if self.rl_bots else ())

    def message(self):
        board = self.ranked([p.hud() for p in self.players.values() if not p.spectator])
        follow = next((p["id"] for p in board if p["bot"]), None) if self.watch else None
        return {
            "type": "states",
            "states": [p.state() for p in self.players.values() if not p.waiting],
            "game": {
                "arcade": True,
                "race_mode": self.mode,
                "watch": self.watch,
                "follow": follow,
                "aborted": self.aborted,
                "track": KI_TRACK if self.mode == "ki" else "roggwil_arcade",
                "max_players": self.max_players,
                "phase": self.phase,
                "race_id": self.race_id,
                "rules": RULES,
                "grid": self.grid,
                "host_id": self.host_id,
                "countdown": round(self.countdown, 2),
                "elapsed": round(self.elapsed, 2),
                "race_laps": self.laps,
                "bot_levels": list(self.bot_levels()),
                "players": board,
                "results": self.results,
                "policy": "KI-Rennen (PPO)" if self.mode == "ki" else "Arcade Multiplayer",
            },
        }

    def save_results(self):
        if self.saved:
            return
        self.saved = True
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.results_path.exists()
        with self.results_path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            if new:
                writer.writerow(["race", "profile", "driver", "laps", "finish_s", "penalty_s"])
            for row in self.results:
                writer.writerow(
                    [self.race_id, self.mode, row["name"], row["lap"], row["finish_time"], row["penalty"]]
                )


def advance_field(players, actions, dt, laps, elapsed, contacts=None):
    """One tick for the whole field. ``contacts`` (a list) receives the index pairs of karts that touched."""
    previous = [p.racer.env.kart.state.copy() for p in players]
    origins = [(p.racer.env.s, p.racer.env.total_progress, p.racer.env.max_progress) for p in players]
    for player, action in zip(players, actions):
        player.step(dt, laps, elapsed, action, defer_laps=True)
    if contacts is not None:
        cars = [p.racer.env.kart for p in players]
        contacts.extend(
            (i, j)
            for i in range(len(cars))
            for j in range(i + 1, len(cars))
            if swept_contact(cars[i], cars[j], previous[i], previous[j])
        )
    changed = resolve(players, previous)
    for i, p in enumerate(players):
        env = p.racer.env
        if i in changed or env.off_track:
            p.contact_until = env.t + 0.12
            env.s, env.lateral, env.idx = env.track.localize(env.kart.x, env.kart.y, hint=env.idx)
            s, progress, peak = origins[i]
            length = env.track.length
            env.total_progress = progress + (env.s - s + length / 2) % length - length / 2
            env.max_progress = max(peak, env.total_progress)
            p.racer.obs = env._observe()
        p.score(laps, elapsed)


def ki_action(player, policy):
    """Trained lap policy on the training observation; the bot level caps the throttle."""
    if policy is None:
        raise RuntimeError("KI-Rennen ohne geladene Policy.")
    steer, throttle = np.clip(np.asarray(policy(player.racer.obs), dtype=np.float32)[:2], -1, 1)
    if throttle > 0:
        throttle *= BOT_LEVELS[player.level]
    return np.array([steer, throttle, -1, -1], dtype=np.float32)


def rule_action(player, opponents=()):
    """Preview curvature, cut toward the apex and choose a clear passing lane."""
    env = player.racer.env
    kart, track = env.kart, env.track
    skill = BOT_LEVELS[player.level]
    attacking = player.level in ("Sport", "Pro")
    look = 3.0 + kart.vx * (0.25 if attacking else 0.27)
    ahead = np.array([look, look + 4, look + 10, look + 18])
    bends = track.curvature_ahead(env.s, ahead)
    corner = bends[0]
    traffic = []
    for rival in opponents:
        if rival is player:
            continue
        gap = (rival.racer.env.s - env.s + track.length / 2) % track.length - track.length / 2
        traffic.append((gap, rival.racer.env.lateral))
    blockers = [
        (gap, lat)
        for gap, lat in traffic
        if 0 < gap < max(7, kart.vx * 0.85) and abs(lat - env.lateral) < 1.8
    ]
    yield_speed = math.inf
    if blockers:
        gap, lateral = min(blockers)
        preferred = -1.45 if lateral >= 0 else 1.45
        # Hold a clear passing lane; include karts already alongside on either side of the lap seam.
        choices = dict.fromkeys([player.passing_lane or preferred, preferred, -preferred])
        for lane in choices:
            if all(abs(lat - lane) > 1.3 for dist, lat in traffic if -3 < dist <= gap + 2):
                player.passing_lane = lane
                break
        else:
            # Boxed in: lift before running into the leader.
            if gap < max(3.5, kart.vx * 0.36):
                yield_speed = max(0.0, kart.vx - 2)
    elif all(abs(dist) >= 5 for dist, _ in traffic):
        player.passing_lane = 0
    offset = player.passing_lane or float(np.clip(corner * 13, -0.95, 0.95))
    target = track.start_pose(env.s + look, offset)
    heading = math.atan2(target[1] - kart.y, target[0] - kart.x)
    error = (heading - kart.yaw + math.pi) % (2 * math.pi) - math.pi
    steer_gain = 3.1 if attacking else 2.4
    steer = np.clip(error * (steer_gain + kart.vx * 0.035), -1, 1)
    # Lateral acceleration budget plus braking distance to each preview point.
    corner_budget = {"Club": 18, "Sport": 23, "Pro": 25}[player.level]
    corner_speeds = np.sqrt(corner_budget * skill * kart.grip / np.maximum(abs(bends), 0.015))
    limits = np.sqrt(corner_speeds**2 + 2 * 13 * np.maximum(ahead - look, 0))
    straight = max(abs(bends[:3])) < 0.035 and abs(error) < 0.16
    boost = straight and skill >= 0.88 and player.energy > 5
    alignment_limit = 32 / (1 + 1.1 * abs(error)) if attacking else 26 / (1 + 1.7 * abs(error))
    target_speed = min((kart.limit + 6 * boost) * skill, min(limits), alignment_limit, yield_speed)
    drift = skill >= 0.88 and abs(steer) > 0.48 and 8 < kart.vx < 18
    return np.array(
        [steer, np.clip((target_speed - kart.vx) * 1.7, -1, 1), 1 if drift else -1, 1 if boost else -1],
        dtype=np.float32,
    )
