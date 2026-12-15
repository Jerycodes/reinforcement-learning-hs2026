import asyncio
import json
import math
import time

import numpy as np
import pytest

from kart_rl.game.arcade import RoomService
from kart_rl.game.driver import KeyboardDriver
from kart_rl.game.race import KI_KEYBOARD, ROOT, ArcadeKart, RaceRoom, TrainingKart
from kart_rl.kart import Kart


def test_arcade_accelerates_and_turns_more_quickly_without_changing_training_kart():
    arcade, training = ArcadeKart(), Kart()
    for kart in (arcade, training):
        kart.reset(0, 0, 0, 0)
        for _ in range(30):
            kart.step(0, 1, 1 / 30)
    assert arcade.vx > training.vx + 3
    assert arcade.vx == pytest.approx(12)
    arcade.step(1, 1, 1 / 30)
    assert arcade.yaw_rate > 0.8
    assert training.p.max_steer == 0.4
    for _ in range(100):
        arcade.step(0, -1, 1 / 30)
    assert arcade.vx == 0 and np.isfinite(arcade.state).all()


def test_each_player_has_own_controls_and_host_only_start(tmp_path):
    server = RaceRoom(results_path=tmp_path / "races.csv")
    one, two = server.join(), server.join()
    assert not server.start(two.id)
    assert not server.start(one.id)
    one.ready = two.ready = True
    assert server.start(one.id)
    server.countdown = 0
    server.tick()
    start_distance = one.racer.env.total_progress
    server.handle(one.id, {"type": "keys", "up": True})
    for _ in range(30):
        one.last_input = time.perf_counter()
        server.tick()
    assert one.racer.env.total_progress - start_distance > 3
    assert two.racer.env.kart.speed == 0
    assert one.racer.env.kart is not two.racer.env.kart
    server.leave(one.id)
    assert server.host_id == two.id and one.id not in server.players


def test_boost_drift_and_stale_input_safety(tmp_path, monkeypatch):
    server = RaceRoom(results_path=tmp_path / "races.csv")
    player = server.join()
    player.racer.env.kart.reset(*player.racer.env.track.start_pose(0), speed=8)
    # Keep this mechanics test away from track barriers; physical movement and
    # player isolation are exercised separately above.
    monkeypatch.setattr(player.racer, "step", lambda action: None)
    server.handle(player.id, {"type": "keys", "up": True, "left": True, "drift": True})
    for _ in range(30):
        player.last_input = time.perf_counter()
        player.step(server.dt, 3, 1)
    assert player.drift_charge >= 0.7
    server.handle(player.id, {"type": "keys", "up": True})
    player.step(server.dt, 3, 1)
    assert player.mini_boost > 0 and player.racer.env.kart.boosting
    server.handle(player.id, {"type": "keys", "up": True, "boost": True})
    before = player.energy
    player.step(server.dt, 3, 1)
    assert player.energy < before
    # NumPy comparisons must not leak numpy.bool into the WebSocket payload.
    assert json.loads(json.dumps(server.message(), allow_nan=False))["states"][0]["boost"] is True
    player.last_input = time.perf_counter() - 2
    player.step(server.dt, 3, 1)
    assert not any(player.keyboard.keys.values()) and not player.boost


def test_race_distance_and_respawn_penalty_cannot_be_spoofed(tmp_path):
    server = RaceRoom(laps=1, results_path=tmp_path / "races.csv")
    player = server.join()
    player.ready = True
    server.start(player.id)
    server.phase = "racing"
    # Spoofing a lap counter or position over the wire has no effect.
    server.handle(player.id, {"type": "state", "lap": 99, "x": 999})
    player.racer.env.laps_done = 4  # line crossing alone does not finish an arcade lap
    server.tick()
    assert player.finish_time is None and not player.laps
    progress = player.racer.env.total_progress
    server.handle(player.id, {"type": "control", "action": "respawn"})
    assert player.penalty == 3 and player.racer.env.total_progress == progress
    env = player.racer.env
    env.total_progress = env.track.length + 1
    server.tick()
    assert player.finish_time is None  # distance alone is insufficient
    player.next_gate = 4  # isolate the terminal crossing after the three sector gates
    env.kart.reset(*env.track.start_pose(env.track.length - 0.1), speed=8)
    env.s, env.lateral, env.idx = env.track.localize(env.kart.x, env.kart.y)
    server.tick()
    assert player.finish_time is not None and server.phase == "finished"
    assert player.finish_time == pytest.approx(server.elapsed + 3)
    assert (tmp_path / "races.csv").read_text().count("arcade") == 1
    server.tick()
    assert (tmp_path / "races.csv").read_text().count("arcade") == 1


def test_late_join_capacity_and_name_sanitization(tmp_path):
    server = RaceRoom(max_players=2, results_path=tmp_path / "races.csv")
    one = server.join()
    one.ready = True
    server.start(one.id)
    two = server.join()
    assert two.waiting
    with pytest.raises(ValueError):
        server.join()
    server.handle(two.id, {"type": "set_name", "name": "<img src=x>Guest"})
    assert "<" not in two.name and ">" not in two.name
    server.handle(one.id, [])
    server.handle(one.id, {"type": "keys", "up": "false"})
    assert not one.keyboard.keys["up"]


def test_two_websocket_players_are_isolated_and_disconnect_cleans_up(tmp_path):
    import websockets

    async def scenario():
        server = RoomService()
        async with websockets.serve(server.handler, "127.0.0.1", 0) as listener:
            port = listener.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}") as one:
                await one.send(json.dumps({"type": "create"}))
                first = json.loads(await one.recv())
                async with websockets.connect(f"ws://127.0.0.1:{port}") as two:
                    await two.send(json.dumps({"type": "join", "room": first["room"]}))
                    room = server.rooms[first["room"]]
                    second = json.loads(await two.recv())
                    assert first["player_id"] != second["player_id"]
                    await one.send(json.dumps({"type": "keys", "up": True}))
                    await two.send(json.dumps({"type": "keys", "left": True}))
                    await asyncio.sleep(0.03)
                    assert room.players[first["player_id"]].keyboard.keys["up"]
                    assert not room.players[second["player_id"]].keyboard.keys["up"]
                await asyncio.sleep(0.03)
                assert second["player_id"] not in room.players
            await asyncio.sleep(0.03)
            assert not server.rooms

    asyncio.run(scenario())


def test_five_clients_private_rooms_and_full_room():
    from contextlib import AsyncExitStack

    import websockets

    async def scenario():
        service = RoomService()
        async with websockets.serve(service.handler, "127.0.0.1", 0) as listener, AsyncExitStack() as stack:
            url = f"ws://127.0.0.1:{listener.sockets[0].getsockname()[1]}"

            async def handshake(**message):
                client = await stack.enter_async_context(websockets.connect(url))
                await client.send(json.dumps(message))
                return client, json.loads(await client.recv())

            _, first = await handshake(type="create")
            _, other = await handshake(type="create")
            key = first["room"]
            assert other["room"] != key
            for _ in range(4):
                _, hello = await handshake(type="join", room=key)
                assert hello["type"] == "hello"
            _, full = await handshake(type="join", room=key)
            _, unknown = await handshake(type="join", room="unknown")
            assert full["type"] == unknown["type"] == "error"
            assert len(service.rooms[key].players) == 5
            assert len(service.rooms[other["room"]].players) == 1

    asyncio.run(scenario())


def test_setup_duplicate_names_and_authority(tmp_path):
    room = RaceRoom(results_path=tmp_path / "results.csv")
    host, guest = room.join(), room.join()
    room.handle(host.id, {"type": "ready", "name": "Kath", "value": True})
    assert room.handle(guest.id, {"type": "ready", "name": "kath", "value": True})
    assert not guest.ready
    room.handle(guest.id, {"type": "bot", "add": True})
    assert len(room.players) == 2
    room.handle(guest.id, {"type": "setup", "car": "GT", "tyre": "Grip"})
    assert guest.racer.env.kart.limit > host.racer.env.kart.limit
    assert guest.racer.env.kart.grip > host.racer.env.kart.grip
    room.handle(guest.id, {"type": "ready", "value": True})
    room.handle(host.id, {"type": "bot", "add": True})
    assert room.start(host.id)
    assert not room.start(host.id)
    room.leave(host.id)
    assert room.host_id == guest.id
    room.phase, room.elapsed = "racing", 600
    results = room.tick()["game"]["results"]
    assert len(results) == 3 and all(p["finish_time"] is None for p in results)


def test_arcade_gym_and_old_checkpoint():
    import gymnasium as gym
    from gymnasium.utils.env_checker import check_env

    from kart_rl.envs.arcade_env import load_arcade_policy
    from kart_rl.game.race import ROOT

    env = gym.make("KartArcade-v0").unwrapped
    check_env(env, skip_render_check=True)
    assert env.action_space.shape == (4,) and env.observation_space.shape == (38,)
    with pytest.raises(ValueError, match="Inkompatibles Modell"):
        load_arcade_policy(ROOT / "runs/driver_validation_v1/winner/best.zip")
    env.close()


def test_grid_clearance_order_and_standing_start(tmp_path, monkeypatch):
    room = RaceRoom(results_path=tmp_path / "results.csv")
    host = room.join()
    for _ in range(4):
        room.join(bot=True)
    host.ready = True
    # Two controlled draws allow the test to distinguish fresh draws from a cached grid.
    draws = iter([False, True])

    def draw(players):
        if next(draws):
            players.reverse()

    monkeypatch.setattr("kart_rl.game.race.random.shuffle", draw)
    assert room.start(host.id)
    order = [slot["id"] for slot in room.grid]
    for slot in room.grid:
        env = room.players[slot["id"]].racer.env
        assert env._clearance() > env.cfg.off_track_margin
        assert min(env.track.localize(x, y)[0] for x, y in env.kart.footprint()) > env.track.length - 18
        assert max(env.track.localize(x, y)[0] for x, y in env.kart.footprint()) < env.track.length - 6
        assert (slot["x"], slot["y"], slot["yaw"]) == pytest.approx((env.kart.x, env.kart.y, env.kart.yaw))
        for other in room.grid[: slot["position"] - 1]:
            # Disjoint bounding circles imply disjoint oriented bodies.
            assert np.hypot(slot["x"] - other["x"], slot["y"] - other["y"]) > np.hypot(
                env.kart.p.length, env.kart.p.width
            )
    initial = room.message()["states"]
    room.handle(host.id, {"type": "keys", "up": True})
    while room.phase == "countdown":
        room.tick()
    assert room.elapsed == 0 and initial == room.message()["states"]
    room.phase = "finished"
    assert room.start(host.id)
    assert [slot["id"] for slot in room.grid] == order[::-1]


def test_first_forward_finish_line_crossing_from_grid(tmp_path):
    from kart_rl.game.race import rule_action

    room = RaceRoom(results_path=tmp_path / "results.csv")
    player = room.join()
    player.ready = True
    room.start(player.id)
    env = player.racer.env
    crossings = 0
    for i in range(6500):
        previous = env.s
        player.step(room.dt, 3, (i + 1) * room.dt, rule_action(player))
        if previous - env.s > env.track.length / 2:
            crossings += 1
            assert len(player.laps) == crossings - 1
            if crossings == 2:
                return
        assert player.finish_time is None
    pytest.fail("Fehlende Start- oder Zielüberfahrt.")


def test_finish_requires_sector_sequence_and_forward_net_distance():
    player = RaceRoom().join()
    env = player.racer.env
    length = env.track.length
    player.step_start_s = length - 0.2
    env.s = 0.15
    for gate, distance in [(2, length), (4, 2.0)]:
        player.next_gate = gate
        env.total_progress = distance
        player.score(3, 1)
        assert not player.laps
    player.next_gate = 4
    env.total_progress = length + env.s
    player.score(3, 2)
    assert len(player.laps) == 1


def test_short_keyboard_tap_is_gentler_at_speed():
    from scripts.measure_arcade_handling import tap

    low, high = [tap(speed, previous=False) for speed in (10, 22)]
    assert 1 < high < low < 2
    assert high < tap(22, previous=True) / 4


KI_MODEL = ROOT / "runs/phase1_v2/best.zip"


def test_ki_room_uses_training_track_physics_and_observation(tmp_path):
    room = RaceRoom(results_path=tmp_path / "races.csv", mode="ki", ki_policy=lambda obs: np.zeros(2))
    assert room.dt == pytest.approx(0.05) and room.max_players == 3
    human = room.join()
    env = human.racer.env
    assert env.track.name == "Race-Inn Roggwil" and env.track.length == pytest.approx(639.6, abs=0.1)
    assert isinstance(env.kart, TrainingKart) and env.kart.p.max_steer == 0.4
    assert human.racer.obs.shape == (30,)
    room.handle(human.id, {"type": "bot", "add": True, "level": "Pro"})
    room.handle(human.id, {"type": "bot", "add": True, "level": "Pro"})
    assert [p.name for p in room.players.values() if p.bot] == ["KI (PPO)", "KI (PPO) 2"]
    bot = next(p for p in room.players.values() if p.bot)
    # Equal pace: same physics for human and policy, only the human input is shaped like arcade.
    assert type(bot.racer.env.kart) is type(env.kart) and bot.racer.env.kart.p == env.kart.p
    assert env.kart.arcade_input and not bot.racer.env.kart.arcade_input
    assert human.keyboard.steer_rate == 2.2 and human.keyboard.steer_return == 8.0
    assert room.handle(human.id, {"type": "bot", "add": True}) == "Alle Startplätze sind belegt."
    room.handle(human.id, {"type": "keys", "up": True, "drift": True, "boost": True})
    assert not human.drift and not human.boost
    assert room.message()["game"]["race_mode"] == "ki"
    with pytest.raises(ValueError):
        RaceRoom(mode="rally")


@pytest.mark.skipif(not KI_MODEL.exists(), reason="phase1_v2 model missing")
def test_ki_bot_drives_three_clean_laps(tmp_path):
    pytest.importorskip("stable_baselines3")
    from kart_rl.game.arcade import load_ki_policy

    room = RaceRoom(laps=3, results_path=tmp_path / "races.csv", mode="ki", ki_policy=load_ki_policy(KI_MODEL))
    bot = room.join(bot=True)
    bot.level = "Pro"
    assert room.start(bot.id)
    while room.phase != "finished":
        room.tick()
    assert len(bot.laps) == 3 and bot.penalty == 0
    print("KI lap times:", [round(t, 2) for t in bot.laps], "best flying:", bot.best_flying)
    assert bot.best_flying is not None and bot.best_flying < 60
    assert "ki" in (tmp_path / "races.csv").read_text()


def test_host_can_abort_a_running_race_without_saving(tmp_path):
    room = RaceRoom(results_path=tmp_path / "races.csv", mode="ki", ki_policy=lambda obs: np.array([0.0, 1.0]))
    host, guest = room.join(), room.join()
    room.handle(host.id, {"type": "bot", "add": True, "level": "Pro"})
    host.ready = guest.ready = True
    assert room.start(host.id)
    room.countdown = 0
    for _ in range(5):
        room.tick()
    assert room.handle(guest.id, {"type": "control", "action": "abort_race"}) is not None
    assert room.phase == "racing"
    room.handle(host.id, {"type": "control", "action": "abort_race"})
    game = room.message()["game"]
    assert room.phase == "finished" and game["aborted"]
    assert all(row["finish_time"] is None for row in game["results"])
    assert not (tmp_path / "races.csv").exists()
    host.ready = guest.ready = True
    assert room.start(host.id) and not room.message()["game"]["aborted"]


def test_stability_aid_stops_keyboard_spins():
    def worst_slip(kart):
        keys = KeyboardDriver(*KI_KEYBOARD)
        kart.reset(0, 0, 0, 13.0)
        keys.throttle, worst = 1.0, 0.0
        keys.set_keys({"left": True, "up": True})  # full lock and full throttle at 47 km/h
        for _ in range(40):
            kart.step(*keys.action(0.05), 0.05)
            worst = max(worst, abs(math.degrees(math.atan2(kart.vy, max(kart.vx, 1.0)))))
        return worst

    assert worst_slip(TrainingKart()) > 45  # the policy's kart spins with held keys
    assert worst_slip(TrainingKart(arcade_input=True)) < 25


def test_arcade_env_config_opponent_slots_and_flying_start():
    import gymnasium as gym
    from gymnasium.utils.env_checker import check_env

    from kart_rl.envs.arcade_env import ArcadeEnv, observation
    from kart_rl.game.race import rule_action

    env = gym.make("KartArcade-v2").unwrapped
    check_env(env, skip_render_check=True)
    assert env.observation_space.shape == (50,)
    with pytest.raises(KeyError):
        ArcadeEnv({"no_such_key": 1})

    # opponent slots: nearest rival within range, empty slots are zero
    room = RaceRoom()
    a, b = room.join(), room.join(bot=True)
    for player, s in ((a, 100.0), (b, 110.0)):
        x, y, yaw = player.racer.env.track.start_pose(s, 0.0)
        player.racer.env.kart.reset(x, y, yaw, 5.0)
        env_ = player.racer.env
        env_.s, env_.lateral, env_.idx = env_.track.localize(x, y)
    obs = observation(a, room.players.values(), 3)
    slots = obs[38:].reshape(3, 4)
    assert slots[0, 3] == 1 and slots[0, 0] == pytest.approx(10 / 30, abs=0.02)
    assert not slots[1:].any()

    # flying start: laps count from the line, barrier contact ends the episode
    env = ArcadeEnv({"random_start": True, "off_track_mode": "terminate", "reward_off_track": -20, "laps": 1,
                     "max_time": 150})
    env.reset(seed=1)
    assert env.player.next_gate == 0 and env.player.racer.env.total_progress == 0
    done = False
    while not done:
        _, _, term, trunc, info = env.step(rule_action(env.player))
        done = term or trunc
    assert info["episode_done"] == "finish" and 40 < info["lap_times"][0] < 70
    env.reset(seed=2)
    done = False
    while not done:
        _, reward, term, trunc, info = env.step(np.array([1, 1, -1, -1], dtype=np.float32))
        done = term or trunc
    assert info["episode_done"] == "off_track" and reward < -15


def test_arcade_policy_with_opponent_slots_loads_and_drives(tmp_path):
    from stable_baselines3 import PPO

    from kart_rl.envs.arcade_env import ArcadeEnv, load_arcade_policy
    from kart_rl.game.race import RULES

    model = PPO("MlpPolicy", ArcadeEnv(), n_steps=64, batch_size=64, device="cpu")
    model.arcade_rules = RULES
    model.save(tmp_path / "bot.zip")
    policy = load_arcade_policy(tmp_path / "bot.zip")
    room = RaceRoom(results_path=tmp_path / "results.csv")
    host = room.join()
    room.join(bot=True)
    host.ready = True
    assert room.start(host.id)
    room.countdown = 0
    for _ in range(3):
        room.tick(policy)
    assert room.phase == "racing"


def test_gate_counts_on_tight_inside_line_but_not_distant_jumps():
    # Measured with a trained bot: 27 m/s on the inside through gate 3 moves the centreline position 2.7 m per tick.
    room = RaceRoom()
    player = room.join()
    env = player.racer.env
    gate = 3 * env.track.length / 4
    for travel, counted in ((2.74, True), (25.0, False)):
        player.next_gate = 3
        player.step_start_s = gate - 1.3
        env.s = player.step_start_s + travel
        player.score(3, 0.0)
        assert (player.next_gate == 4) is counted


def test_rl_bot_level_only_with_arcade_policy(tmp_path):
    room = RaceRoom(results_path=tmp_path / "races.csv")
    host = room.join()
    assert "RL" not in room.message()["game"]["bot_levels"]
    assert room.handle(host.id, {"type": "bot", "add": True, "level": "RL"}) == "Unbekannte Bot-Stufe."

    room = RaceRoom(results_path=tmp_path / "races.csv", rl_bots=True)
    host = room.join()
    assert room.message()["game"]["bot_levels"] == ["Club", "Sport", "Pro", "RL"]
    room.handle(host.id, {"type": "bot", "add": True, "level": "RL"})
    room.handle(host.id, {"type": "bot", "add": True, "level": "Pro"})
    rl_bot, rule_bot = (p for p in room.players.values() if p.bot)
    called = []
    policy = lambda player, field: called.append(player.id) or np.zeros(4)  # noqa: E731
    host.ready = True
    assert room.start(host.id)
    room.countdown = 0
    for _ in range(5):
        room.tick(policy)
    # only the RL bot asks the policy, the Pro bot keeps its rule driver
    assert called and set(called) == {rl_bot.id}
    assert rule_bot.id not in called
    assert not RaceRoom(mode="ki", ki_policy=lambda obs: np.zeros(2), rl_bots=True).rl_bots
