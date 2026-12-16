"""Start and stop child processes the same way on macOS, Linux and Windows.

The dashboard starts trainings, live servers and games as their own processes and later stops
them "like Ctrl+C", so that a trainer still writes ``checkpoints/last.zip``. On macOS/Linux this
is SIGINT to the child's process group. Windows has no process groups in that sense (``os.killpg``
does not exist there): the child gets its own console process group and receives Ctrl+Break,
which the child turns into ``KeyboardInterrupt`` with :func:`stop_like_ctrl_c`.
"""
from __future__ import annotations

import os
import signal
import subprocess

WINDOWS = os.name == "nt"


def child_kwargs() -> dict:
    """``subprocess.Popen`` keyword arguments for a child that :func:`interrupt` can stop later."""
    if WINDOWS:
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def interrupt(proc: subprocess.Popen) -> bool:
    """Send Ctrl+C (Windows: Ctrl+Break) to a running child and its worker processes."""
    if proc.poll() is not None:
        return False
    try:
        if WINDOWS:
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
    except (ProcessLookupError, OSError):
        return False
    return True


def stop_like_ctrl_c() -> None:
    """Make the dashboard's Stop raise KeyboardInterrupt in this process (call it early in main).

    - SIGINT: Python ignores Ctrl+C when it was started with SIGINT ignored, which happens when the
      dashboard itself runs in the background (``nohup … &``, a service, a script). Install the
      normal handler explicitly so Stop always works.
    - Windows: the dashboard sends Ctrl+Break; handle it like Ctrl+C.
    """
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
