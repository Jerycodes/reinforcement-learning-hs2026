"""Responsive arcade kart racing, with one authoritative kart per browser."""

import asyncio
import functools
import http.server
import json
import secrets
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

from websockets.exceptions import ConnectionClosed

from .race import KI_TRACK, RL_LEVEL, RaceRoom
from .server import ROOT

KI_OBS, KI_ACT = 30, 2  # phase1 lap policies (15 lidar rays, 6 lookaheads)


def load_ki_policy(path):
    """Load a phase1 SB3 policy for the KI race; check the shapes before unpickling anything."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with ZipFile(path) as archive:
        metadata = json.loads(archive.read("data"))
    if (
        metadata.get("observation_space", {}).get("_shape") != [KI_OBS]
        or metadata.get("action_space", {}).get("_shape") != [KI_ACT]
    ):
        raise ValueError(f"Inkompatibles Modell: {KI_OBS} Beobachtungen und {KI_ACT} Aktionen erforderlich.")
    from ..agents import load_policy

    policy = load_policy(path, deterministic=True)
    policy.path = str(path)
    return policy


class RoomService:
    def __init__(self, laps=3, bot_policy=None, ki_policy=None):
        self.rooms = {}
        self.clients = {}
        self.next_tick = {}
        self.laps = laps
        self.bot_policy = bot_policy
        self.ki_policy = ki_policy

    async def handler(self, ws):
        room = player = token = None
        try:
            request = json.loads(await asyncio.wait_for(ws.recv(), 15))
            if not isinstance(request, dict):
                raise TypeError("Ungültige Anfrage.")
            if request.get("type") == "create":
                if len(self.rooms) >= 32:
                    raise ValueError("Der Server ist voll.")
                mode = request.get("mode", "arcade")
                if mode not in ("arcade", "ki"):
                    raise ValueError("Unbekannter Modus.")
                if mode == "ki" and self.ki_policy is None:
                    raise ValueError("KI-Rennen ist auf diesem Server nicht verfügbar (keine Policy geladen).")
                watch = request.get("watch") is True
                token = secrets.token_urlsafe(18)
                room = self.rooms[token] = RaceRoom(
                    1 if watch else self.laps, mode=mode, ki_policy=self.ki_policy,
                    rl_bots=self.bot_policy is not None, watch=watch,
                )
            elif request.get("type") == "join":
                token = request.get("room")
                room = self.rooms.get(token) if isinstance(token, str) else None
            if room is None:
                raise ValueError("Rennraum unbekannt oder bereits geschlossen.")
            if room.watch and room.host_id is not None:
                raise ValueError("Zuschau-Raum: hier fährt nur die KI.")
            player = room.join(profile=request.get("profile"), spectator=room.watch)
            if room.watch:
                # Original: phase1 PPO at full throttle. Arcade: the trained arcade model, else the best rule bot.
                room.start_watch("Pro" if room.mode == "ki" or self.bot_policy is None else RL_LEVEL)
            await ws.send(
                json.dumps(
                    {
                        "type": "hello",
                        "mode": "game",
                        "arcade": True,
                        "room": token,
                        "player_id": player.id,
                        "host_id": room.host_id,
                        "driver": player.name,
                        "race_mode": room.mode,
                        "watch": room.watch,
                        "track": KI_TRACK if room.mode == "ki" else "roggwil_arcade",
                        "policy": "KI-Rennen (PPO)" if room.mode == "ki" else "Arcade",
                        "policies": [],
                        "schema": [],
                    }
                )
            )
            self.clients[ws] = token
            async for raw in ws:
                try:
                    error = room.handle(player.id, json.loads(raw))
                except (ValueError, RecursionError):
                    error = "Ungültige Nachricht."
                if error:
                    await ws.send(json.dumps({"type": "error", "message": error}))
        except (TypeError, ValueError, asyncio.TimeoutError, RecursionError) as exc:
            await ws.send(json.dumps({"type": "error", "message": str(exc)}))
        except ConnectionClosed:
            pass
        finally:
            self.clients.pop(ws, None)
            if player:
                room.leave(player.id)
            if room is not None and room.host_id is None:
                for pid in list(room.players):
                    room.leave(pid)
                self.rooms.pop(token, None)
                self.next_tick.pop(token, None)

    async def run(self):
        import websockets

        while True:
            # Every room advances at its own rate: arcade 30 Hz, KI race 20 Hz (training dt).
            now = time.perf_counter()
            for token, room in list(self.rooms.items()):
                due = self.next_tick.get(token, now)
                if now < due:
                    continue
                payload = json.dumps(room.tick(self.bot_policy), allow_nan=False)
                websockets.broadcast([ws for ws, key in self.clients.items() if key == token], payload)
                # Catch up after a stall instead of running a burst of ticks.
                self.next_tick[token] = due + room.dt if now - due < 0.25 else now + room.dt
            wake = min(self.next_tick.values(), default=time.perf_counter() + 1 / 30)
            await asyncio.sleep(max(0.001, wake - time.perf_counter()))


class ArcadeAssets(http.server.SimpleHTTPRequestHandler):
    """Serve only the viewer and track assets when the game is shared over LAN."""

    def send_head(self):
        path = Path(self.translate_path(urlsplit(self.path).path)).resolve()
        if not any(path.is_relative_to((ROOT / prefix).resolve()) for prefix in ("viewer", "kart_rl/data")):
            self.send_error(404)
            return None
        return super().send_head()

    def list_directory(self, path):
        self.send_error(404)


async def serve(args):
    import websockets

    host = "0.0.0.0" if args.lan else "127.0.0.1"
    bot_policy = None
    if args.arcade_policy:
        from ..envs.arcade_env import load_arcade_policy

        try:
            bot_policy = load_arcade_policy(args.arcade_policy)
            print(f"RL-Bot: Policy {args.arcade_policy}", flush=True)
        except (OSError, ValueError, KeyError, ImportError) as exc:
            print(f"RL-Bot nicht verfügbar: {exc}", flush=True)
    ki_policy = None
    if getattr(args, "ki_policy", None):
        try:
            ki_policy = load_ki_policy(args.ki_policy)
            print(f"KI-Rennen: Policy {ki_policy.path}", flush=True)
        except (OSError, ValueError, KeyError, ImportError) as exc:
            print(f"KI-Rennen nicht verfügbar: {exc}", flush=True)
    server = RoomService(args.race_laps, bot_policy, ki_policy)
    handler = functools.partial(ArcadeAssets, directory=str(ROOT))
    httpd = http.server.ThreadingHTTPServer((host, args.http), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://localhost:{args.http}/viewer/?game&arcade&ws={args.ws}"
    try:
        async with websockets.serve(server.handler, host, args.ws, max_size=2048):
            print(f"Arcade ready: {url}", flush=True)
            if args.open:
                import webbrowser

                webbrowser.open(url)
            await server.run()
    finally:
        httpd.shutdown()
        httpd.server_close()
