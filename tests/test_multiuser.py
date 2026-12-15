"""Shared-machine settings: personal port blocks, CPU budget, thread limit."""
import socket

import pytest

from kart_rl import multiuser


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("KART_RL_PORT_BASE", "KART_RL_MAX_ENVS", "KART_RL_THREADS"):
        monkeypatch.delenv(name, raising=False)


def test_defaults_without_variables():
    assert multiuser.http_port() == 8000
    assert multiuser.ws_port() == 8765
    assert multiuser.dashboard_port() == 8080
    assert multiuser.tensorboard_port() == 6006
    assert multiuser.ws_pool().start == 8765
    assert multiuser.clamp_envs(32) == 32
    assert multiuser.torch_threads() is None
    assert multiuser.summary() == "single-user defaults"


def test_personal_port_block(monkeypatch):
    monkeypatch.setenv("KART_RL_PORT_BASE", "18100")
    assert multiuser.http_port() == 18100
    assert multiuser.ws_port() == 18101
    assert multiuser.tensorboard_port() == 18106
    assert multiuser.dashboard_port() == 18180
    pool = multiuser.ws_pool()
    assert (pool.start, pool.stop) == (18110, 18130)
    used = {multiuser.http_port(), multiuser.ws_port(), multiuser.tensorboard_port(), multiuser.dashboard_port()}
    assert not used & set(pool) and all(18100 <= p < 18200 for p in used | set(pool))


@pytest.mark.parametrize("value", ["abc", "80", "70000"])
def test_invalid_port_base(monkeypatch, value):
    monkeypatch.setenv("KART_RL_PORT_BASE", value)
    with pytest.raises(SystemExit):
        multiuser.port_base()


def test_cpu_budget_and_threads(monkeypatch):
    monkeypatch.setenv("KART_RL_MAX_ENVS", "6")
    assert multiuser.clamp_envs(10) == 6
    assert multiuser.clamp_envs(4) == 4
    assert multiuser.clamp_envs(4, per=3) == 2          # PBT: workers * n_envs <= budget
    assert multiuser.clamp_envs(4, per=8) == 1          # never below one env
    assert multiuser.torch_threads() == 6               # update threads follow the budget ...
    monkeypatch.setenv("KART_RL_THREADS", "2")
    assert multiuser.torch_threads() == 2               # ... unless set explicitly


def test_dashboard_reuses_and_skips_ports(monkeypatch):
    from kart_rl.dashboard.server import Experiments

    monkeypatch.setenv("KART_RL_PORT_BASE", "47100")
    exps = Experiments()
    pool = list(multiuser.ws_pool())
    first = exps._take_port()
    assert first == pool[0]
    busy = socket.socket()
    busy.bind(("127.0.0.1", pool[1]))                   # another user / program holds the next port
    busy.listen()
    try:
        assert exps._take_port() == pool[2]
        for _ in range(len(pool) - 3):
            exps._take_port()
        assert exps._take_port() == pool[0]             # wraps around: ports of finished runs are reused
    finally:
        busy.close()
