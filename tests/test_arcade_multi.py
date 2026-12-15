import numpy as np

from kart_rl.envs.arcade_multi import ArcadeMultiVecEnv, contact_faults, place_grid
from kart_rl.game.race import RaceRoom, advance_field, rule_action


def test_vec_env_slots_windows_and_terminal_observation():
    vec = ArcadeMultiVecEnv({"rooms": 2, "learners": 2, "opponents": 1, "window": 1.0, "grid_share": 0.5})
    obs = vec.reset()
    assert vec.num_envs == 4 and obs.shape == (4, 50)
    # opponents drawn as rule bots while the snapshot pool is empty
    assert all(role[0] == "rule" for roles in vec.roles for role in roles.values())
    for _ in range(31):  # 1 s at 30 Hz -> every window ends once
        actions = np.stack([rule_action(p, list(vec.rooms[r].players.values())) for r, p in vec.slots])
        obs, rewards, dones, infos = vec.step(actions)
    assert dones.all() and all("terminal_observation" in info for info in infos)
    assert np.isfinite(rewards).all() and obs.shape == (4, 50)
    assert all(vec.elapsed[r] < 0.1 for r in range(2))


def test_rear_end_contact_is_the_rear_karts_fault():
    room = RaceRoom()
    front, rear = room.join(bot=True), room.join(bot=True)
    place_grid([rear], 50.0, 15.0)
    # front kart 3 m straight ahead of the rear kart's nose direction, slow
    env = rear.racer.env
    k = env.kart
    fx, fy = k.x + 3.0 * np.cos(k.yaw), k.y + 3.0 * np.sin(k.yaw)
    fenv = front.racer.env
    fenv.kart.reset(fx, fy, k.yaw, 2.0)
    fenv.s, fenv.lateral, fenv.idx = fenv.track.localize(fx, fy)
    pairs = []
    for _ in range(10):
        speeds = {p.id: p.racer.env.kart.vx for p in (front, rear)}
        actions = [np.array([0, 0, -1, -1], np.float32), np.array([0, 1, -1, -1], np.float32)]
        advance_field([front, rear], actions, room.dt, 999, 0.0, pairs)
        if pairs:
            break
    assert pairs
    touched, fault = contact_faults([front, rear], pairs, speeds)
    assert touched[front.id] and touched[rear.id]
    assert fault[rear.id] and not fault[front.id]


def test_contact_counts_once_per_incident():
    from kart_rl.envs.arcade_multi import contact_faults
    from kart_rl.game.race import RaceRoom

    room = RaceRoom(laps=1, max_players=2)
    a, b = room.join(bot=True), room.join(bot=True)
    for p in (a, b):
        p.reset()
    players, speeds, touching = [a, b], {a.id: 5.0, b.id: 5.0}, set()
    first = contact_faults(players, [(0, 1)], speeds, touching)[0]
    again = contact_faults(players, [(0, 1)], speeds, touching)[0]
    apart = contact_faults(players, [], speeds, touching)[0]
    new = contact_faults(players, [(0, 1)], speeds, touching)[0]
    assert first[a.id] == 1 and again[a.id] == 0 and apart[a.id] == 0 and new[a.id] == 1
    assert contact_faults(players, [(0, 1)], speeds)[0][a.id] == 1  # without the set: every tick counts


def test_watch_room_runs_one_ai_lap_without_a_spectator_kart():
    room = RaceRoom(laps=1, watch=True)
    host = room.join(profile={"name": "Zuschauer", "avatar": "Fuchs", "car": "Club", "tyre": "Standard"},
                     spectator=True)
    room.start_watch("Pro")
    msg = room.message()
    bot = msg["game"]["follow"]
    assert [s["id"] for s in msg["states"]] == [bot] != host.id
    assert [p["id"] for p in msg["game"]["players"]] == [bot]
    for _ in range(3000):
        if room.tick()["game"]["phase"] == "finished":
            break
    assert room.phase == "finished" and room.results[0]["finish_time"] is not None
    assert not room.saved  # watch laps never go to races.csv
    room.handle(host.id, {"type": "control", "action": "restart"})
    assert room.phase == "countdown"
