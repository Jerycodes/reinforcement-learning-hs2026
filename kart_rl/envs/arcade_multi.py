"""Stage 2: several karts per room, one shared policy (self-play plus rule bots).

SB3 trains one agent per env slot. ``ArcadeMultiVecEnv`` therefore exposes every *learning*
kart of every room as one slot of a ``VecEnv``: with 5 rooms and 2 learners per room PPO
sees 10 envs that share the same weights. The other karts in a room are opponents that do
not learn: rule bots (Club/Sport/Pro) or frozen snapshots of the policy (``add_snapshot``).

A room runs one *window* (``window`` seconds) as a scenario, then it is set up anew:
either a grid start at the line or a tight pack at a random spot with flying speed, so
traffic situations are frequent. A learner whose kart touches the barrier (or stands still)
ends its PPO episode but keeps driving, the room is not reset for it.

Reward per learner and step: progress in metres, minus time, plus ``reward_position`` per
place gained (minus per place lost), ``reward_contact`` per kart-kart contact and
``reward_contact_fault`` on top when it ran into a kart ahead from behind (ramming must
not pay), ``reward_off_track`` once on barrier contact. With ``contact_per_incident`` a contact
counts once when two karts start touching, not on every tick they stay in contact.
"""

import copy
from dataclasses import asdict, dataclass, field

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from ..game.race import CARS, TYRES, RaceRoom, advance_field, rule_action
from .arcade_env import observation

LEVELS = ("Club", "Sport", "Pro")


@dataclass
class ArcadeMultiConfig:
    rooms: int = 5
    learners: int = 2                  # learning karts per room (shared policy)
    opponents: int = 2                 # non-learning karts per room
    opponent_mix: dict = field(default_factory=lambda: {"rule": 0.5, "snapshot": 0.5})
    rule_levels: tuple = LEVELS        # levels drawn for rule bots
    window: float = 45.0               # [s] one scenario per room, then a new setup
    grid_share: float = 0.3            # share of windows that start from the grid at the line
    pack_speed_max: float = 12.0       # [m/s] flying pack start speed (uniform from 4)
    opponent_slots: int = 3
    reward_time: float = 0.2
    reward_off_track: float = -20.0
    reward_steer_change: float = 0.05
    stuck_time: float = 5.0
    reward_position: float = 1.0
    reward_contact: float = -0.5
    reward_contact_fault: float = -3.0
    contact_per_incident: bool = False  # True: count a contact once per touch, not per tick

    @classmethod
    def from_dict(cls, d: dict | None) -> "ArcadeMultiConfig":
        c = cls()
        for k, v in (d or {}).items():
            if not hasattr(c, k):
                raise KeyError(f"unknown multi-kart env config key '{k}'")
            setattr(c, k, tuple(v) if k == "rule_levels" else v)
        if c.learners < 1 or c.opponents < 0 or c.learners + c.opponents > 8:
            raise ValueError("learners >= 1, opponents >= 0, at most 8 karts per room")
        return c

    def to_dict(self) -> dict:
        return asdict(self)


def place_grid(players, s0=0.0, speed=0.0):
    """Two-wide grid upstream of ``s0`` (same spacing as ``RaceRoom.start``); progress counts from ``s0``."""
    for index, player in enumerate(players):
        env = player.racer.env
        offset = -8 - 3.8 * (index // 2) - 0.85 * (index % 2)
        lateral = 1.55 if index % 2 == 0 else -1.55
        x, y, yaw = env.track.start_pose(s0 + offset, lateral)
        env.kart.reset(x, y, yaw, speed)
        env.s, env.lateral, env.idx = env.track.localize(x, y)
        length = env.track.length
        env.total_progress = env.max_progress = (env.s - s0 + length / 2) % length - length / 2
        player.next_gate = 0
        player.racer.obs = env._observe()


def places(players):
    order = sorted(players, key=lambda p: -p.racer.env.total_progress)
    return {p.id: i + 1 for i, p in enumerate(order)}


def contact_faults(players, pairs, speeds, previous=None):
    """Per player: number of contacts and of contacts where it hit a kart ahead from behind while faster.

    ``speeds``: forward speed per player id *before* the tick (after it the impulse has already swapped them).
    ``previous``: set of id pairs that touched in the last tick; if given, those are skipped (one count per
    incident) and the set is updated in place to this tick's pairs.
    """
    touched = dict.fromkeys((p.id for p in players), 0)
    fault = dict.fromkeys((p.id for p in players), 0)
    now = {frozenset((players[i].id, players[j].id)) for i, j in pairs}
    for i, j in pairs:
        a, b = players[i], players[j]
        if previous is not None and frozenset((a.id, b.id)) in previous:
            continue
        touched[a.id] += 1
        touched[b.id] += 1
        ea, eb = a.racer.env, b.racer.env
        length = ea.track.length
        gap = (eb.s - ea.s + length / 2) % length - length / 2  # > 0: b ahead of a
        rear, front = (a, b) if gap > 0 else (b, a)
        if speeds[rear.id] > speeds[front.id]:
            fault[rear.id] += 1
    if previous is not None:
        previous.clear()
        previous.update(now)
    return touched, fault


class ArcadeMultiVecEnv(VecEnv):
    def __init__(self, config=None, seed=0):
        self.cfg = config if isinstance(config, ArcadeMultiConfig) else ArcadeMultiConfig.from_dict(config)
        cfg = self.cfg
        self.rng = np.random.default_rng(seed)
        self.rooms = []
        for _ in range(cfg.rooms):
            room = RaceRoom(laps=999, max_players=cfg.learners + cfg.opponents)
            for _ in range(cfg.learners + cfg.opponents):
                room.join(bot=True)
            self.rooms.append(room)
        # slot -> (room index, learner player)
        self.slots = [(r, p) for r, room in enumerate(self.rooms) for p in list(room.players.values())[: cfg.learners]]
        self.snapshots = []  # frozen policies: obs -> action
        self.roles = [{} for _ in self.rooms]  # player id -> ("rule", level) | ("snapshot", policy)
        self.elapsed = [0.0] * cfg.rooms
        self.place = [{} for _ in self.rooms]
        self.touching = [set() for _ in self.rooms]  # id pairs in contact during the last tick
        self.stuck = {}
        self.prev_steer = {}
        n_obs = observation(self.slots[0][1], (), cfg.opponent_slots).shape
        super().__init__(
            len(self.slots),
            spaces.Box(-10, 10, shape=n_obs, dtype=np.float32),
            spaces.Box(-1, 1, shape=(4,), dtype=np.float32),
        )
        self.actions = np.zeros((self.num_envs, 4), dtype=np.float32)

    # ---------------------------------------------------------------- opponents
    def add_snapshot(self, policy, keep=5):
        """Add a frozen copy of an SB3 policy to the opponent pool (oldest dropped beyond ``keep``)."""
        frozen = copy.deepcopy(policy).eval()
        self.snapshots.append(lambda obs: frozen.predict(obs, deterministic=True)[0])
        del self.snapshots[:-keep]

    def _draw_role(self):
        kinds, weights = zip(*self.cfg.opponent_mix.items())
        weights = np.asarray(weights, float) / sum(weights)
        kind = kinds[self.rng.choice(len(kinds), p=weights)]
        if kind == "snapshot" and self.snapshots:
            return ("snapshot", self.snapshots[self.rng.integers(len(self.snapshots))])
        if kind not in ("rule", "snapshot"):
            raise ValueError(f"unknown opponent kind '{kind}' (rule | snapshot)")
        return ("rule", str(self.rng.choice(self.cfg.rule_levels)))

    # ---------------------------------------------------------------- scenario
    def _setup(self, r):
        cfg, room = self.cfg, self.rooms[r]
        players = list(room.players.values())
        learners = {p.id for room_index, p in self.slots if room_index == r}
        for p in players:
            p.racer.env.kart.configure(str(self.rng.choice(list(CARS))), str(self.rng.choice(list(TYRES))))
            p.reset()
        self.roles[r] = {}
        for p in players:
            if p.id not in learners:
                role = self._draw_role()
                self.roles[r][p.id] = role
                if role[0] == "rule":
                    p.level = role[1]
        order = [players[i] for i in self.rng.permutation(len(players))]
        if self.rng.random() < cfg.grid_share:
            place_grid(order, 0.0, 0.0)
        else:
            track = players[0].racer.env.track
            place_grid(order, float(self.rng.uniform(0, track.length)), float(self.rng.uniform(4, cfg.pack_speed_max)))
        self.elapsed[r] = 0.0
        self.touching[r] = set()
        self.place[r] = places(players)
        for p in players:
            self.stuck[r, p.id] = 0.0
            self.prev_steer[r, p.id] = 0.0

    def _obs(self, r, player):
        return observation(player, self.rooms[r].players.values(), self.cfg.opponent_slots)

    # ---------------------------------------------------------------- VecEnv API
    def reset(self):
        if self._seeds[0] is not None:
            self.rng = np.random.default_rng(self._seeds[0])
        self._reset_seeds()
        for r in range(len(self.rooms)):
            self._setup(r)
        return np.stack([self._obs(r, p) for r, p in self.slots])

    def step_async(self, actions):
        self.actions = np.clip(np.asarray(actions, dtype=np.float32), -1, 1)

    def step_wait(self):
        cfg = self.cfg
        # player ids repeat in every room (p1, p2, ...): key by (room, id)
        action_of = {(r, p.id): self.actions[i] for i, (r, p) in enumerate(self.slots)}
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos = [{} for _ in range(self.num_envs)]
        obs = np.zeros((self.num_envs,) + self.observation_space.shape, dtype=np.float32)
        slot_index = {(r, p.id): i for i, (r, p) in enumerate(self.slots)}
        for r, room in enumerate(self.rooms):
            players = list(room.players.values())
            before = {p.id: p.racer.env.total_progress for p in players}
            speeds = {p.id: p.racer.env.kart.vx for p in players}
            actions = []
            for p in players:
                role = self.roles[r].get(p.id)
                if role is None:
                    actions.append(action_of[r, p.id])
                elif role[0] == "rule":
                    actions.append(rule_action(p, players))
                else:
                    actions.append(np.clip(role[1](self._obs(r, p)), -1, 1))
            pairs = []
            self.elapsed[r] += room.dt
            advance_field(players, actions, room.dt, room.laps, self.elapsed[r], pairs)
            touched, fault = contact_faults(players, pairs, speeds,
                                            self.touching[r] if cfg.contact_per_incident else None)
            now = places(players)
            window_over = self.elapsed[r] >= cfg.window
            for p in players:
                key = (r, p.id)
                if key not in slot_index:
                    continue
                i, env = slot_index[key], p.racer.env
                wall = bool(env.off_track)
                self.stuck[key] = self.stuck[key] + room.dt if env.kart.speed < 0.5 else 0.0
                stuck = cfg.stuck_time > 0 and self.stuck[key] >= cfg.stuck_time
                steer = float(action_of[key][0])
                rewards[i] = (
                    env.total_progress - before[p.id]
                    - room.dt * cfg.reward_time
                    - cfg.reward_steer_change * (steer - self.prev_steer[key]) ** 2
                    + cfg.reward_position * (self.place[r][p.id] - now[p.id])
                    + cfg.reward_contact * touched[p.id]
                    + cfg.reward_contact_fault * fault[p.id]
                    + cfg.reward_off_track * float(wall or stuck)
                )
                self.prev_steer[key] = steer
                crashed = wall or stuck
                if crashed:
                    self.stuck[key] = 0.0
                    self.prev_steer[key] = 0.0
                dones[i] = crashed or window_over
                infos[i] = {
                    "wall_contact": wall,
                    "contact": touched[p.id],
                    "fault": fault[p.id],
                    "place": now[p.id],
                    "TimeLimit.truncated": window_over and not crashed,
                }
            self.place[r] = now
            if window_over:
                for p in players:
                    if (r, p.id) in slot_index:
                        infos[slot_index[r, p.id]]["terminal_observation"] = self._obs(r, p)
                self._setup(r)
            for p in players:
                if (r, p.id) in slot_index:
                    i = slot_index[r, p.id]
                    obs[i] = self._obs(r, p)
                    if dones[i] and not window_over:
                        infos[i]["terminal_observation"] = obs[i].copy()  # crashed kart drives on
        return obs, rewards, dones, infos

    def close(self):
        for room in self.rooms:
            for p in room.players.values():
                p.racer.env.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.cfg, attr_name)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self.cfg, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        if method_name != "set_config":
            raise AttributeError(method_name)
        key, value = method_args
        if not hasattr(self.cfg, key):
            raise KeyError(key)
        setattr(self.cfg, key, value)
        return [None] * len(self._get_indices(indices))

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))


def evaluate_arcade_race(policy, slots=3, opponents=3, level="Pro", laps=3, car="Club", tyre="Standard",
                         max_time=300.0):
    """The policy starts from the last grid place against ``opponents`` rule bots, deterministic.

    ``policy``: obs -> action. Returns place, finish time (None = DNF), lap times and contacts
    (counted once per touch, not per tick).
    """
    room = RaceRoom(laps=laps, max_players=opponents + 1)
    field_ = [room.join(bot=True) for _ in range(opponents + 1)]
    me = field_[-1]
    for p in field_:
        p.racer.env.kart.configure(car, tyre)
        p.reset()
        p.level = level
    place_grid(field_, 0.0, 0.0)  # behind the line, like RaceRoom.start; the policy starts last
    elapsed, touched, fault, touching = 0.0, 0, 0, set()
    while elapsed < max_time:
        moving = [p for p in field_ if p.finish_time is None]
        if not moving:
            break
        elapsed += room.dt
        actions = [
            np.clip(policy(observation(p, moving, slots)), -1, 1) if p is me else rule_action(p, moving)
            for p in moving
        ]
        pairs = []
        speeds = {p.id: p.racer.env.kart.vx for p in moving}
        advance_field(moving, actions, room.dt, laps, elapsed, pairs)
        t, f = contact_faults(moving, pairs, speeds, touching)
        touched += t.get(me.id, 0)
        fault += f.get(me.id, 0)
    ranking = sorted(field_, key=lambda p: (p.finish_time is None, p.finish_time or 0, -p.racer.env.total_progress))
    result = {
        "place": ranking.index(me) + 1,
        "finish_time": me.finish_time,
        "laps": list(me.laps),
        "contacts": touched,
        "faults": fault,
        "opponent_times": [p.finish_time for p in field_ if p is not me],
    }
    for p in field_:
        p.racer.env.close()
    return result
