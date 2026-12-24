"""Exposure proxy labels.

``metadata/audit_labels.csv`` is the frozen label table used by the audit. The
rules below document how it was derived. They are *proxies* built from public
documentation, not verified training membership.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from . import config as C

LABEL_FILE = C.METADATA_ROOT / "audit_labels.csv"


def load_labels(model: str) -> dict[str, bool]:
    """``{dataset: is_leaked}``; reference models carry no label (always False)."""
    df = pd.read_csv(LABEL_FILE)
    if model in C.REFERENCES:
        return dict.fromkeys(df["dataset"], False)
    return dict(zip(df["dataset"], df[model].astype(bool)))


def _names(file: Path) -> set[str]:
    return {line.strip().lower() for line in file.read_text(encoding="utf-8").splitlines() if line.strip()}


def _base(dataset: str) -> str:
    parts = dataset.split("/")
    return parts[1] if parts[0] == "pretrain" else parts[0]


def derive_label(model: str, dataset: str) -> bool:
    """Re-derive one label. Missing source lists raise instead of meaning 'clean'."""
    base = _base(dataset).lower()
    if model in ("chronos", "tirex"):
        names = _names(C.METADATA_ROOT / "chronos_datasets_names.txt")
        return any(n in base or base in n for n in names)
    if model == "timesfm":
        names = {n.split("(")[0].strip().replace(" ", "_").replace("-", "_")
                 for n in _names(C.METADATA_ROOT / "timesfm_data.txt")}
        return any(n in base or base in n for n in names)
    if model in ("kairos", "moirai2"):
        return dataset.startswith("pretrain/")
    if model == "moirai1":
        root = os.environ.get("LOTSA_DATA_ROOT")
        if not root or not Path(root).is_dir():
            raise FileNotFoundError("Set LOTSA_DATA_ROOT to a local LOTSA copy to re-derive Moirai-1 labels")
        return (Path(root) / _base(dataset)).exists()
    raise KeyError(model)
