"""Model factory. Upstream packages are imported lazily, one environment per model."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from .. import config as C
from .base import ProbeModel

#: environment variable -> default checkpoint
CHECKPOINTS = {
    "chronos": ("CHRONOS_MODEL", "amazon/chronos-bolt-base"),
    "kairos": ("KAIROS_MODEL", "mldi-lab/Kairos_50m"),
    "moirai1": ("MOIRAI_MODEL", "Salesforce/moirai-1.0-R-small"),
    "moirai2": ("MOIRAI2_MODEL", "Salesforce/moirai-2.0-R-small"),
    "timesfm": ("TIMESFM_MODEL", "google/timesfm-2.0-500m-pytorch"),
    "tirex": ("TIREX_MODEL", "NX-AI/TiRex"),
    "visionts": ("VISIONTS_CKPT_DIR", str(C.CHECKPOINT_ROOT / "visionts")),
}


def checkpoint(key: str) -> str | None:
    if key not in CHECKPOINTS:
        return None
    env, default = CHECKPOINTS[key]
    return os.environ.get(env, default)


def add_repo(env: str, subdir: str = "") -> None:
    """Prepend an optional local upstream checkout to ``sys.path``."""
    if os.environ.get(env):
        path = Path(os.environ[env]).expanduser() / subdir
        if not path.is_dir():
            raise FileNotFoundError(f"{env} points to a missing directory: {path}")
        sys.path.insert(0, str(path))


def build_model(key: str, device) -> ProbeModel:
    """Construct a probe model. Seed the RNG first: the readout head is random."""
    ckpt = checkpoint(key)
    if key == "chronos":
        from .chronos import ChronosProbe as cls
    elif key == "kairos":
        from .kairos import KairosProbe as cls
    elif key == "moirai1":
        from .moirai import Moirai1Probe as cls
    elif key == "moirai2":
        from .moirai import Moirai2Probe as cls
    elif key == "timesfm":
        from .timesfm import TimesFMProbe as cls
    elif key == "tirex":
        from .tirex import TiRexProbe as cls
    elif key == "visionts":
        from .visionts import VisionTSProbe as cls
    elif key == "scratch_cnn":
        from .scratch import ScratchCNN
        return ScratchCNN().to(device)
    elif key == "scratch_transformer":
        from .scratch import ScratchTransformer
        return ScratchTransformer().to(device)
    else:
        raise KeyError(f"no trainable model for {key!r}")
    return cls.load(ckpt, device).to(device)
