"""Repeated calibration/test splits over dataset families."""
from __future__ import annotations

import numpy as np

from . import config as C


def family(dataset: str) -> str:
    """``electricity/H`` -> ``electricity``; every ``pretrain/<x>`` is its own family."""
    parts = dataset.split("/")
    return "/".join(parts[:2]) if parts[0] == "pretrain" else parts[0]


def build_units(datasets: list[str], y: np.ndarray, group: str = "family") -> tuple[list[list[int]], np.ndarray]:
    """Groups that never straddle a split. Mixed-label families fall back to single datasets."""
    if group not in ("family", "none"):
        raise ValueError(group)
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(datasets):
        groups.setdefault(family(name) if group == "family" else name, []).append(i)
    units = []
    for idx in groups.values():
        units.extend([idx] if len(set(y[idx])) == 1 else [[i] for i in idx])
    return units, np.array([y[u[0]] for u in units], dtype=int)


def _take(rng, pool: list[int], sizes: list[int], target: int) -> list[int]:
    """Shuffle ``pool`` in place and take units up to ``target``, keeping some for test."""
    total = sum(sizes[u] for u in pool)
    rng.shuffle(pool)
    taken, count = [], 0
    for u in pool:
        if count + sizes[u] == total and total > 1 and count > 0:
            continue
        taken.append(u)
        count += sizes[u]
        if count >= target:
            break
    return taken


def make_splits(datasets: list[str], y: np.ndarray, *, n_repeats: int = C.N_REPEATS, seed: int = 0,
                group: str = "family") -> list[tuple[np.ndarray, np.ndarray]]:
    """Calibration = 80% of clean datasets plus as many leaked ones; test = the rest."""
    units, labels = build_units(datasets, np.asarray(y, dtype=int), group)
    sizes = [len(u) for u in units]
    clean = [u for u in range(len(units)) if labels[u] == 0]
    leaked = [u for u in range(len(units)) if labels[u] == 1]
    if not clean or not leaked:
        raise ValueError("both clean and leaked datasets are required")
    n_clean, n_leaked = (sum(sizes[u] for u in p) for p in (clean, leaked))

    splits = []
    for r in range(n_repeats):
        rng = np.random.default_rng(seed + 10007 * r)
        calib = _take(rng, list(clean), sizes, max(1, round(C.CLEAN_CALIB_FRAC * n_clean)))
        target = min(round(C.LEAKED_CALIB_RATIO * sum(sizes[u] for u in calib)), n_leaked)
        calib += _take(rng, list(leaked), sizes, max(1, target))
        ci = sorted(i for u in calib for i in units[u])
        ti = sorted(set(range(len(datasets))) - set(ci))
        if not ti:
            raise ValueError("empty test split")
        splits.append((np.array(ci), np.array(ti)))
    return splits
