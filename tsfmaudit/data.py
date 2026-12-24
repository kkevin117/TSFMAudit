"""Arrow loading and first-window construction."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import config as C

def dataset_path(name: str) -> Path:
    if name.startswith("pretrain/"):
        return C.GIFTEVAL_PRETRAIN_ROOT / name.split("/", 1)[1]
    return C.GIFTEVAL_ROOT / name


def window_manifest() -> dict[str, dict]:
    """``{dataset: {files, window_sha256}}`` of the windows behind the reported traces."""
    return json.loads((C.METADATA_ROOT / "window_manifest.json").read_text(encoding="utf-8"))


def arrow_files(name: str) -> list[Path]:
    """Arrow shards to read, in a deterministic order.

    The original runs read shards in ``glob`` order, which depends on the file
    system. For audited datasets that order is pinned in the manifest: sorting
    instead would select different series for 71 of the 137 datasets. Any other
    dataset uses sorted order.
    """
    path = dataset_path(name)
    if not path.is_dir():
        raise FileNotFoundError(path)
    pinned = window_manifest().get(name)
    if pinned:
        return [path / f for f in pinned["files"]]
    files = sorted(path.glob("*.arrow")) or sorted(path.glob("*/*.arrow"))
    if not files:
        raise FileNotFoundError(f"no Arrow files under {path}")
    return files


def _clean(raw, min_len: int) -> np.ndarray | None:
    """Flatten, interpolate <50% missing values, reject short/constant series."""
    if raw is None:
        return None
    x = np.asarray(raw, dtype=np.float32)
    if x.ndim != 1:
        x = x.flatten()
    if len(x) < min_len:
        return None
    bad = ~np.isfinite(x)
    if bad.any():
        if bad.sum() >= len(x) * 0.5:
            return None
        x[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), x[~bad])
    return x if np.std(x) > 1e-6 else None


def load_series(name: str, max_samples: int = C.MAX_SAMPLES) -> list[np.ndarray]:
    """First ``max_samples`` usable series, streamed batch by batch."""
    import pyarrow as pa
    import pyarrow.ipc as ipc

    series: list[np.ndarray] = []
    for file in arrow_files(name):
        with pa.memory_map(str(file), "r") as source:
            reader = ipc.open_stream(source)
            if "target" not in reader.schema.names:
                continue
            for batch in reader:
                for raw in batch.column(batch.schema.get_field_index("target")):
                    x = _clean(raw.as_py(), C.CONTEXT_LENGTH + C.PRED_LENGTH)
                    if x is not None:
                        series.append(x)
                    if len(series) >= max_samples:
                        return series
    return series


class Windows:
    """First (context, target) window per series, z-scored with context statistics."""

    def __init__(self, series: list[np.ndarray]):
        L, H = C.CONTEXT_LENGTH, C.PRED_LENGTH
        contexts, targets, means, stds = [], [], [], []
        for s in series:
            ctx, tgt = s[:L].astype(np.float32), s[L:L + H].astype(np.float32)
            mean, std = np.mean(ctx), np.std(ctx)
            if std < 1e-6:
                std = 1.0
            contexts.append((ctx - mean) / std)
            targets.append((tgt - mean) / std)
            means.append(mean)
            stds.append(std)
        self.context = np.asarray(contexts, dtype=np.float32).reshape(-1, L)
        self.target = np.asarray(targets, dtype=np.float32).reshape(-1, H)
        self.mean = np.asarray(means, dtype=np.float32)
        self.std = np.asarray(stds, dtype=np.float32)
        if not (np.isfinite(self.context).all() and np.isfinite(self.target).all()):
            raise FloatingPointError("non-finite normalized window")

    def __len__(self) -> int:
        return len(self.context)

    def __getitem__(self, i: int) -> dict:
        import torch

        return {
            "context": torch.from_numpy(self.context[i]),
            "target": torch.from_numpy(self.target[i]),
            "mean": torch.tensor(self.mean[i]),
            "std": torch.tensor(self.std[i]),
            "index": i,
        }

    def sha256(self) -> str:
        return hashlib.sha256(self.context.tobytes() + self.target.tobytes()).hexdigest()
