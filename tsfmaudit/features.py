"""Trace loading and candidate/reference feature construction."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

EPS = 1e-6
DYNAMICS = ("loss", "drop", "aulc", "grad", "ws", "eff", "grad_loss_ratio")


@dataclass
class Traces:
    """Per-epoch quantities, each ``[dataset, epoch]``."""

    datasets: list[str]
    labels: np.ndarray
    epochs: list[int]
    values: dict[str, np.ndarray]


def load_traces(root: Path, spec: C.ModelSpec, datasets: list[str] | None = None) -> Traces:
    """Read ``summary.csv`` / ``epoch_metrics.csv``; missing or non-finite entries raise."""
    folder = Path(root) / spec.out_dir
    summary = pd.read_csv(folder / "summary.csv")
    summary = summary[summary["num_samples"] >= C.MIN_SAMPLES].set_index("dataset")
    datasets = list(summary.index) if datasets is None else datasets
    absent = set(datasets) - set(summary.index)
    if absent:
        raise ValueError(f"{folder}: missing datasets {sorted(absent)[:5]}")

    df = pd.read_csv(folder / "epoch_metrics.csv")
    epochs = list(range(C.PROBE_EPOCHS + 1))

    def table(column):
        x = df.pivot(index="dataset", columns="epoch", values=column).reindex(index=datasets, columns=epochs)
        if not np.isfinite(x.to_numpy()).all():
            raise ValueError(f"{folder}: incomplete or non-finite '{column}'")
        return x.to_numpy(dtype=float)

    loss, grad, ws = table("loss"), table("grad_norm"), table("weight_shift")
    aulc = loss.copy()
    aulc[:, 1:] = np.cumsum(0.5 * (loss[:, :-1] + loss[:, 1:]), axis=1) / np.arange(1, len(epochs))
    # Undefined (NaN) when the initial loss is exactly zero, e.g. Stat on electricity/H.
    base = np.where(loss[:, :1] > 0, loss[:, :1], np.nan)
    drop = (base - loss) / base
    values = dict(loss=loss, drop=drop, aulc=aulc, grad=grad, ws=ws,
                  eff=drop / (ws + EPS), grad_loss_ratio=grad / (loss + EPS))
    return Traces(datasets, summary.loc[datasets, "is_leaked"].astype(int).to_numpy(), epochs, values)


def reference_features(cand: Traces, ref: Traces) -> dict[str, np.ndarray]:
    """Candidate-minus-reference and candidate/reference features for one reference."""
    c, r = cand.values, ref.values
    d = {k: c[k] - r[k] for k in ("loss", "drop", "aulc", "grad", "ws", "eff")}

    def ratio(k):
        return c[k] / (r[k] + EPS)

    return {
        "d_loss": d["loss"], "d_drop": d["drop"], "d_aulc": d["aulc"], "d_grad": d["grad"], "d_ws": d["ws"],
        "r_loss": ratio("loss"), "r_grad": ratio("grad"),
        "d_eff": d["eff"], "inter_ld": d["loss"] * d["drop"], "r_drop": ratio("drop"), "r_ws": ratio("ws"),
        "d_loss_norm": d["loss"] / (c["loss"] + r["loss"] + EPS),
        "d_grad_norm_n": d["grad"] / (c["grad"] + r["grad"] + EPS),
    }


@dataclass
class FeatureSet:
    names: list[str]                 # "det:<x>" or "<reference>:<x>"
    tensors: dict[str, np.ndarray]   # candidate -> [dataset, epoch, feature]

    def select(self, keep) -> dict[str, np.ndarray]:
        idx = [i for i, n in enumerate(self.names) if keep(n)]
        return {k: x[:, :, idx] for k, x in self.tensors.items()}


def _stack(blocks: dict[str, dict[str, np.ndarray]]) -> FeatureSet:
    """Stack features, dropping any that is undefined for some candidate/dataset/epoch."""
    names = [n for n in next(iter(blocks.values())) if all(np.isfinite(b[n]).all() for b in blocks.values())]
    return FeatureSet(names, {k: np.stack([b[n] for n in names], axis=2) for k, b in blocks.items()})


def build_features(cands: dict[str, Traces], refs: dict[str, dict[str, Traces]]) -> FeatureSet:
    """Candidate dynamics followed by one block per reference (55 columns in the paper setup)."""
    blocks = {}
    for key, cand in cands.items():
        block = {f"det:{k}": cand.values[k] for k in DYNAMICS}
        for ref_key, ref in refs[key].items():
            block.update({f"{ref_key}:{k}": v for k, v in reference_features(cand, ref).items()})
        blocks[key] = block
    return _stack(blocks)


REPRESENTATIONS = {
    "difference": lambda c, r: c - r,
    "ratio": lambda c, r: c / (r + EPS),
    "interaction": lambda c, r: c * r,
}


def build_representations(cands: dict[str, Traces], refs: dict[str, dict[str, Traces]],
                          ref_key: str) -> dict[str, FeatureSet]:
    """Single-reference representation ablation over the raw dynamics."""
    out = {name: _stack({key: {f"{name}:{k}": fn(cand.values[k], refs[key][ref_key].values[k]) for k in DYNAMICS}
                         for key, cand in cands.items()})
           for name, fn in REPRESENTATIONS.items()}
    parts = list(out.values())
    out["full_concat"] = FeatureSet(
        [n for p in parts for n in p.names],
        {key: np.concatenate([p.tensors[key] for p in parts], axis=2) for key in cands})
    return out


#: Feature-family ablation of the all-reference model.
FEATURE_FAMILIES = {
    "loss": {"loss", "aulc", "d_loss", "d_aulc", "r_loss", "d_loss_norm"},
    "loss_drop": {"drop", "d_drop", "r_drop"},
    "efficiency": {"eff", "d_eff"},
    "displacement": {"ws", "d_ws", "r_ws"},
}
