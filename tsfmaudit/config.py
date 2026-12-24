"""Paths, model registry and the fixed audit protocol (single source of truth)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


DATA_ROOT = _env_path("DATA_ROOT", REPO_ROOT / "data")
GIFTEVAL_ROOT = _env_path("GIFTEVAL_ROOT", DATA_ROOT / "GIFT-Eval")
GIFTEVAL_PRETRAIN_ROOT = _env_path("GIFTEVAL_PRETRAIN_ROOT", DATA_ROOT / "GIFT-Eval-Pretrain")
OUTPUT_DIR = _env_path("OUTPUT_DIR", REPO_ROOT / "outputs")
CHECKPOINT_ROOT = _env_path("CHECKPOINT_ROOT", REPO_ROOT / "checkpoints")
METADATA_ROOT = _env_path("METADATA_ROOT", REPO_ROOT / "metadata")

# ---- Probe protocol -------------------------------------------------------
CONTEXT_LENGTH = 128
PRED_LENGTH = 24
MAX_SAMPLES = 50
MIN_SAMPLES = 30
BATCH_SIZE = 4
PROBE_EPOCHS = 10
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
SEED = 42

# ---- Audit protocol -------------------------------------------------------
N_REPEATS = 30
CLEAN_CALIB_FRAC = 0.8
LEAKED_CALIB_RATIO = 1.0
FFT_K = (10, 20, 30)          # TS-Min-K% FFT baseline


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display: str       # value of the model_name column
    out_dir: str       # sub-directory of OUTPUT_DIR
    lr: float = 1e-3


CANDIDATES = {
    s.key: s
    for s in (
        ModelSpec("chronos", "Chronos", "chronos_sft"),
        ModelSpec("kairos", "Kairos", "kairos_sft"),
        ModelSpec("moirai1", "Moirai1", "moirai1_sft"),
        ModelSpec("moirai2", "Moirai2", "moirai2_sft"),
        ModelSpec("timesfm", "TimesFM2.0", "timesfm2p0_sft", lr=1e-4),
        ModelSpec("tirex", "TiRex", "tirex_sft"),
    )
}
REFERENCES = {
    s.key: s
    for s in (
        ModelSpec("scratch_cnn", "ScratchCNN", "scratch_cnn_sft"),
        ModelSpec("scratch_transformer", "ScratchTransformer", "scratch_transformer_sft"),
        ModelSpec("stat", "Stat", "stat_sft"),
        ModelSpec("visionts", "VisionTS", "visionts_sft"),
    )
}
MODELS = {**CANDIDATES, **REFERENCES}
