#!/usr/bin/env python3
"""Audit tables from the probe traces in OUTPUT_DIR.

    python run_audit.py                          # main comparison, all 30 splits
    python run_audit.py --suite representation   # X_diff / X_ratio / ... ablation
    python run_audit.py --suite feature_family
    python run_audit.py --probe-lengths 2 4 6 8 10

Every method is averaged over all 30 splits.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from tsfmaudit import config as C
from tsfmaudit.features import FEATURE_FAMILIES, build_features, build_representations, load_traces
from tsfmaudit.scoring import mcc, score_histgb, score_scalar
from tsfmaudit.splits import make_splits

METHOD = ["group", "method", "probe_length"]
METRICS = ["mcc", "macro_f1", "balanced_acc", "auroc", "auprc", "tpr", "fpr"]
SHOWN = ["mcc", "mcc_sd", "macro_f1", "balanced_acc", "auroc", "fpr"]


def main_methods(cands, refs) -> dict:
    f = build_features(cands, refs)
    methods = {("tsfmaudit", "no_ref"): f.select(lambda n: n.startswith("det:"))}
    for r in C.REFERENCES:
        methods["tsfmaudit", f"ref_{r}"] = f.select(lambda n, r=r: n.startswith(f"{r}:"))
    methods["tsfmaudit", "all_ref"] = f.select(lambda n: not n.startswith("det:"))
    methods["tsfmaudit", "all_ref_det"] = f.tensors
    return methods


def representation_methods(cands, refs) -> dict:
    methods = {("candidate_only", "candidate_only"): build_features(cands, refs).select(lambda n: n.startswith("det:"))}
    for r in C.REFERENCES:
        for name, f in build_representations(cands, refs, r).items():
            methods[f"ref_{r}", name] = f.tensors
    return methods


def family_methods(cands, refs) -> dict:
    f = build_features(cands, refs)
    methods = {("feature_family", k): f.select(lambda n, v=v: n.split(":")[1] in v) for k, v in FEATURE_FAMILIES.items()}
    methods["feature_family", "full"] = f.tensors
    return methods


SUITES = {"main": main_methods, "representation": representation_methods, "feature_family": family_methods}


def baseline_scores(root: Path, spec, cand, refs) -> dict[str, np.ndarray]:
    loss = cand.values["loss"][:, 0]
    out = {"raw_loss": loss, "loss_drop_rate": cand.values["drop"][:, -1]}
    for r, ref in refs.items():
        out[f"lira_ratio_{r}"] = loss / (ref.values["loss"][:, 0] + 1e-8)
    path = root / spec.out_dir / "fft_scores.csv"
    if path.exists():
        fft = pd.read_csv(path).set_index("dataset").loc[cand.datasets]
        out.update({f"ts_mink_fft_k{k}": fft[f"mink_k{k}"].to_numpy(float) for k in C.FFT_K})
    else:
        print(f"warning: {path} not found; TS-MinK-FFT skipped for {spec.display}")
    return out


def _job(args):
    head, x, y, calib, test, fp_k, lengths = args
    with threadpool_limits(1):
        if lengths is None:
            return [dict(**head, probe_length=C.PROBE_EPOCHS, **score_scalar(x, y, calib, test, fp_k=fp_k))]
        return [dict(**head, **r) for r in score_histgb(x, y, calib, test, fp_k=fp_k, probe_lengths=lengths)]


def summarize(splits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average splits within a candidate, then candidates with equal weight (SD across candidates)."""
    per = splits.groupby(METHOD + ["candidate"], sort=False)[METRICS].mean().reset_index()
    counts = splits.groupby(METHOD + ["candidate"], sort=False).size()
    g = per.groupby(METHOD, sort=False)
    table = g[METRICS].mean().join(g[METRICS].std(ddof=1), rsuffix="_sd")
    pooled = splits.groupby(METHOD, sort=False)[["tp", "tn", "fp", "fn"]].sum()
    table["micro_mcc"] = [mcc(*map(int, r)) for r in pooled.to_numpy()]
    table["n_candidates"] = g.size()
    table["splits_per_candidate"] = int(counts.iloc[0]) if counts.nunique() == 1 else -1
    return per, table.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", type=Path, default=C.OUTPUT_DIR, help="directory with <model>_sft/ folders")
    ap.add_argument("--out", type=Path, help="default: <traces>/audit/<suite>")
    ap.add_argument("--suite", choices=SUITES, default="main")
    ap.add_argument("--candidates", nargs="+", choices=C.CANDIDATES, default=list(C.CANDIDATES))
    ap.add_argument("--fp-k", type=int, default=0)
    ap.add_argument("--group-split", choices=("family", "none"), default="family")
    ap.add_argument("--probe-lengths", type=int, nargs="+", default=[C.PROBE_EPOCHS])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if not all(1 <= t <= C.PROBE_EPOCHS for t in args.probe_lengths):
        ap.error(f"--probe-lengths must lie in 1..{C.PROBE_EPOCHS}")

    cands = {k: load_traces(args.traces, C.CANDIDATES[k]) for k in args.candidates}
    refs = {k: {r: load_traces(args.traces, s, c.datasets) for r, s in C.REFERENCES.items()} for k, c in cands.items()}
    methods = SUITES[args.suite](cands, refs)

    jobs = []
    for key, cand in cands.items():
        splits = make_splits(cand.datasets, cand.labels, group=args.group_split)
        scalar = baseline_scores(args.traces, C.CANDIDATES[key], cand, refs[key]) if args.suite == "main" else {}
        entries = [(("baseline", m), x, None) for m, x in scalar.items()]
        entries += [(m, x[key], tuple(args.probe_lengths)) for m, x in methods.items()]
        for (group, method), x, lengths in entries:
            for i, (calib, test) in enumerate(splits):
                head = dict(group=group, method=method, candidate=key, split=i)
                jobs.append((head, x, cand.labels, calib, test, args.fp_k, lengths))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for part in pool.map(_job, jobs, chunksize=8) for r in part]
    result = pd.DataFrame(rows)

    out = args.out or args.traces / "audit" / args.suite
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "per_split.csv", index=False)
    per, table = summarize(result)
    per.to_csv(out / "per_candidate.csv", index=False)
    table.to_csv(out / "summary.csv", index=False)
    print(table[METHOD + SHOWN].round(3).to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
