#!/usr/bin/env python3
"""Fine-tuning traces for one model over the audited datasets.

    python run_probe.py --model chronos --device cuda:0
    python run_probe.py --model chronos --shard 0/4     # one of four parallel workers

Every dataset leaves a JSON receipt, so an interrupted run resumes where it
stopped. summary.csv, epoch_metrics.csv and fft_scores.csv are rebuilt from the
receipts and only written once all datasets are present.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import pandas as pd
import torch

from tsfmaudit import config as C
from tsfmaudit.data import Windows, load_series, window_manifest
from tsfmaudit.labels import load_labels
from tsfmaudit.models import build_model, checkpoint
from tsfmaudit.probe import run_probe, run_stat, set_seed


def write_atomic(path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def merge(out, datasets) -> bool:
    """Rebuild the CSV tables if every receipt exists."""
    paths = [out / "datasets" / f"{d.replace('/', '__')}.json" for d in datasets]
    missing = sum(not p.exists() for p in paths)
    if missing:
        print(f"{missing}/{len(paths)} datasets still missing; tables not written")
        return False
    records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    summary, epochs, fft = [], [], []
    for r in records:
        head = dict(dataset=r["dataset"], model_name=r["model_name"], is_leaked=r["is_leaked"])
        losses = [t["loss"] for t in r["trace"]]
        init, final = losses[0], r["final_loss"]
        aulc = sum((a + b) / 2 for a, b in zip(losses, losses[1:])) / (len(losses) - 1)
        summary.append(dict(**head, num_samples=r["num_samples"], initial_loss=init, final_loss=final,
                            loss_decrease_rate=(init - final) / init if init > 0 else 0.0, aulc=aulc,
                            first_batch_grad_norm=r["first_batch_grad_norm"],
                            total_weight_shift=r["trace"][-1]["weight_shift"]))
        epochs += [dict(**head, **t) for t in r["trace"]]
        fft.append(dict(**head, **r["fft"]))
    for name, rows in (("summary", summary), ("epoch_metrics", epochs), ("fft_scores", fft)):
        write_atomic(out / f"{name}.csv", pd.DataFrame(rows).to_csv(index=False, lineterminator="\n"))
    print(f"wrote {out}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=C.MODELS, required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--datasets", nargs="+", help="subset of metadata/audit_labels.csv (default: all)")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th dataset starting at i")
    ap.add_argument("--allow-window-drift", action="store_true",
                    help="do not require the windows recorded in metadata/window_manifest.json")
    args = ap.parse_args()

    spec = C.MODELS[args.model]
    labels = load_labels(args.model)
    unknown = set(args.datasets or ()) - set(labels)
    if unknown:
        ap.error(f"not in metadata/audit_labels.csv: {sorted(unknown)}")
    index, count = map(int, args.shard.split("/"))
    if not 0 <= index < count:
        ap.error("--shard must satisfy 0 <= i < n")
    selected = (args.datasets or list(labels))[index::count]

    out = C.OUTPUT_DIR / spec.out_dir
    (out / "datasets").mkdir(parents=True, exist_ok=True)
    protocol = dict(model=args.model, checkpoint=checkpoint(args.model), lr=spec.lr, epochs=C.PROBE_EPOCHS,
                    context=C.CONTEXT_LENGTH, horizon=C.PRED_LENGTH, batch_size=C.BATCH_SIZE,
                    max_samples=C.MAX_SAMPLES, weight_decay=C.WEIGHT_DECAY, seed=C.SEED)

    expected = {} if args.allow_window_drift else window_manifest()
    model = initial = None
    for i, name in enumerate(selected, 1):
        receipt = out / "datasets" / f"{name.replace('/', '__')}.json"
        if receipt.exists():
            if json.loads(receipt.read_text(encoding="utf-8"))["protocol"] != protocol:
                raise RuntimeError(f"{receipt} was produced under a different protocol")
            continue
        if model is None and args.model != "stat":
            set_seed()
            model = build_model(args.model, args.device)
            initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        started = time.monotonic()
        windows = Windows(load_series(name))
        if len(windows) < C.MIN_SAMPLES:
            raise RuntimeError(f"{name}: only {len(windows)} usable series")
        if name in expected and windows.sha256() != expected[name]["window_sha256"]:
            raise RuntimeError(f"{name}: windows differ from metadata/window_manifest.json (different data "
                               "version?). Pass --allow-window-drift to run anyway.")
        result = (run_stat(windows) if args.model == "stat"
                  else run_probe(model, initial, windows, lr=spec.lr, device=args.device))
        record = dict(dataset=name, model_name=spec.display, is_leaked=labels[name], num_samples=len(windows),
                      window_sha256=windows.sha256(), protocol=protocol, **result)
        write_atomic(receipt, json.dumps(record, indent=1))
        print(f"[{i}/{len(selected)}] {name}: {result['trace'][0]['loss']:.4g} -> {result['final_loss']:.4g} "
              f"({time.monotonic() - started:.1f}s)", flush=True)
    merge(out, list(labels))


if __name__ == "__main__":
    main()
