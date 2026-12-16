"""Load PPO weights with explicitly rebuilt, portable training schedules."""

import json
from zipfile import ZipFile


def load_portable_ppo(path, ppo_config, *, learning_rate=None, **kwargs):
    """Replace cloudpickled schedules before SB3 deserializes them.

    Python 3.14 schedule bytecode from the original Mac checkpoint cannot be
    executed by Python 3.12 on Windows. Numerical policy/optimizer weights are
    still loaded by SB3. This deliberately uses a constant learning rate from
    the explicit config, rather than resuming the old linear schedule.
    """
    from stable_baselines3 import PPO

    with ZipFile(path) as archive:
        data = json.loads(archive.read("data"))
    clip_vf = data.get("clip_range_vf")
    if isinstance(clip_vf, dict):
        raise TypeError("scheduled clip_range_vf needs an explicit portable replacement")
    lr = float(learning_rate if learning_rate is not None else ppo_config["learning_rate"])
    return PPO.load(
        path,
        custom_objects={
            "learning_rate": lr,
            "lr_schedule": None,
            "clip_range": float(ppo_config["clip_range"]),
            "clip_range_vf": clip_vf,
        },
        **kwargs,
    )


def load_ppo_for_inference(path, **kwargs):
    """Load an SB3 PPO model only to act (``predict``), on any Python version.

    SB3 stores the learning-rate and clip schedules as cloudpickled bytecode, which only runs on the
    Python version that saved it: ``runs/phase1_v2/best.zip`` comes from Python 3.14 (Mac),
    ``runs/arcade_v2/best.zip`` from Python 3.10. Loaded elsewhere, SB3 warns ("Could not deserialize
    object ...") or the process crashes without a message. Acting needs only the network weights, so
    the schedules are replaced by constants before SB3 deserializes them.
    """
    from stable_baselines3 import PPO

    with ZipFile(path) as archive:
        data = json.loads(archive.read("data"))
    clip_vf = data.get("clip_range_vf")
    kwargs.setdefault("device", "cpu")
    return PPO.load(
        path,
        custom_objects={
            "learning_rate": 0.0,
            "lr_schedule": None,
            "clip_range": 0.2,
            "clip_range_vf": None if isinstance(clip_vf, dict) else clip_vf,
        },
        **kwargs,
    )
