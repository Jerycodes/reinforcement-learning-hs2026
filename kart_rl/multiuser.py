"""Settings for a computer that several people share (e.g. one Mac Studio for the whole group).

All servers of this project listen on 127.0.0.1 only, so everybody on one machine shares one
port space, and nothing stops two trainings from asking for all CPU cores. Three optional
environment variables solve both (put them in the shell profile of each account):

``KART_RL_PORT_BASE``  personal block of 100 ports, e.g. 18100. Layout (offset from the base):

    +0         viewer HTTP: live server, game, ``train_sb3.py --stream`` (default 8000)
    +1         websocket of a stand-alone live server / game / ``--stream`` (default 8765)
    +6         TensorBoard (suggestion: ``tensorboard --logdir runs --port $((KART_RL_PORT_BASE + 6))``)
    +10 … +29  websockets started from the dashboard (default 8765 … 8864)
    +80        experiment dashboard (default 8080)
    +30 … +79, +81 … +99 are not used by this project (free for other projects of the same person)

``KART_RL_MAX_ENVS``   CPU budget of the person in cores. Trainings use at most this many
    parallel environments (``n_envs``; PBT: ``workers * n_envs``) and, unless ``KART_RL_THREADS``
    is set, the same number of PyTorch threads for the PPO update.

``KART_RL_THREADS``    PyTorch threads for the PPO update (default: all cores, or ``KART_RL_MAX_ENVS``).

Without the variables everything behaves exactly as before (single user on a laptop).
"""
from __future__ import annotations

import os
import socket

DEFAULT_HTTP = 8000
DEFAULT_WS = 8765
DEFAULT_DASHBOARD = 8080
DEFAULT_TENSORBOARD = 6006
POOL_SIZE = 20          # dashboard websockets with a port base
DEFAULT_POOL_SIZE = 100  # dashboard websockets without a port base (8765 … 8864)


def _int_env(name: str, lo: int, hi: int) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        raise SystemExit(f"{name} must be a whole number, got {raw!r}") from None
    if not lo <= value <= hi:
        raise SystemExit(f"{name} must be between {lo} and {hi}, got {value}")
    return value


def port_base() -> int | None:
    return _int_env("KART_RL_PORT_BASE", 1024, 65_400)


def http_port() -> int:
    b = port_base()
    return DEFAULT_HTTP if b is None else b


def ws_port() -> int:
    b = port_base()
    return DEFAULT_WS if b is None else b + 1


def tensorboard_port() -> int:
    b = port_base()
    return DEFAULT_TENSORBOARD if b is None else b + 6


def dashboard_port() -> int:
    b = port_base()
    return DEFAULT_DASHBOARD if b is None else b + 80


def ws_pool() -> range:
    """Websocket ports the dashboard may hand out to the processes it starts."""
    b = port_base()
    return range(DEFAULT_WS, DEFAULT_WS + DEFAULT_POOL_SIZE) if b is None else range(b + 10, b + 10 + POOL_SIZE)


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def max_envs() -> int | None:
    return _int_env("KART_RL_MAX_ENVS", 1, 1024)


def clamp_envs(n_envs: int, per: int = 1, what: str = "n_envs") -> int:
    """Limit ``n_envs`` so that ``per * n_envs`` stays within KART_RL_MAX_ENVS (prints a note)."""
    budget = max_envs()
    if budget is None or per * n_envs <= budget:
        return n_envs
    limited = max(1, budget // max(per, 1))
    print(f"note: {what} {n_envs} -> {limited} (KART_RL_MAX_ENVS={budget}"
          + (f", {per} workers" if per > 1 else "") + ")")
    return limited


def torch_threads() -> int | None:
    """Threads for the PPO update: KART_RL_THREADS, else KART_RL_MAX_ENVS, else None (PyTorch default)."""
    explicit = _int_env("KART_RL_THREADS", 1, 1024)
    return explicit if explicit is not None else max_envs()


def apply_torch_threads(explicit: int | None = None) -> int | None:
    """Set the PyTorch thread count (CLI value wins over the environment). Returns what was set."""
    n = explicit or torch_threads()
    if n:
        import torch

        torch.set_num_threads(int(n))
    return n


def summary() -> str:
    """One line for logs and the dashboard header."""
    parts = []
    if port_base() is not None:
        pool = ws_pool()
        parts.append(f"ports {port_base()}… (dashboard {dashboard_port()}, ws {pool.start}–{pool.stop - 1})")
    if max_envs() is not None:
        parts.append(f"budget {max_envs()} cores")
    return ", ".join(parts) if parts else "single-user defaults"
