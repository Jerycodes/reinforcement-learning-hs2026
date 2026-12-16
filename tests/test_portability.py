"""Models load on any Python version; the dashboard stops children the same way on every OS."""
import subprocess
import sys
import time
from pathlib import Path

import pytest

from kart_rl import procs

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("snippet", [
    # phase1 model saved with Python 3.14 (Mac): used by the KI race, live server, game, evaluate.py
    "from kart_rl.agents import load_policy; import numpy as np; "
    "p = load_policy('runs/phase1_v2/best.zip'); print(p(np.zeros(30, np.float32)))",
    # arcade model saved with Python 3.10: the lobby's RL bot
    "from kart_rl.envs.arcade_env import load_arcade_policy; load_arcade_policy('runs/arcade_v2/best.zip'); print('ok')",
])
def test_shipped_models_load_on_this_python(snippet):
    for model in ("runs/phase1_v2/best.zip", "runs/arcade_v2/best.zip"):
        if model in snippet and not (ROOT / model).exists():
            pytest.skip(f"{model} not in this checkout")
    # own process: an incompatible pickle can crash the interpreter instead of raising
    res = subprocess.run([sys.executable, "-c", snippet], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-2000:]


def test_interrupt_acts_like_ctrl_c(tmp_path):
    marker = tmp_path / "saved.txt"
    child = (
        "import time, pathlib\n"
        "from kart_rl import procs\n"
        "procs.stop_like_ctrl_c()\n"
        "try:\n"
        "    print('ready', flush=True)\n"
        "    time.sleep(60)\n"
        "except KeyboardInterrupt:\n"
        f"    pathlib.Path({str(marker)!r}).write_text('saved')\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", child], cwd=ROOT, stdout=subprocess.PIPE, text=True,
                            **procs.child_kwargs())
    assert proc.stdout.readline().strip() == "ready"
    assert procs.interrupt(proc)
    proc.wait(timeout=20)
    assert marker.read_text() == "saved"          # handled like Ctrl+C, so a trainer would save last.zip
    assert not procs.interrupt(proc)              # already finished: nothing to do, no error


def test_no_posix_only_calls_left_in_dashboard():
    src = (ROOT / "kart_rl" / "dashboard" / "server.py").read_text(encoding="utf-8")
    assert "killpg" not in src and "getpgid" not in src and "start_new_session" not in src
