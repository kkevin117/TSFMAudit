"""Splits, features and calibration rules on synthetic traces (no models, no data)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tsfmaudit import config as C
from tsfmaudit.features import build_features, load_traces
from tsfmaudit.labels import derive_label, load_labels
from tsfmaudit.scoring import fp_threshold, metrics, score_histgb
from tsfmaudit.splits import build_units, family, make_splits

ROOT = Path(__file__).resolve().parent.parent
LABELS = pd.read_csv(ROOT / "metadata" / "audit_labels.csv")


@pytest.fixture(scope="session")
def traces(tmp_path_factory):
    root, rng = tmp_path_factory.mktemp("traces"), np.random.default_rng(0)
    names = LABELS["dataset"].tolist()
    for key, spec in C.MODELS.items():
        folder = root / spec.out_dir
        folder.mkdir()
        loss = np.exp(rng.normal(size=(len(names), 1)) - 0.05 * np.arange(11) * rng.random((len(names), 1)))
        grad, ws = rng.random(loss.shape), np.arange(11) * rng.random((len(names), 1))
        if key == "stat":
            loss[:], grad[:], ws[:] = loss[:, :1], 0, 0
            loss[names.index("electricity/H")] = 0
        labels = load_labels(key)
        pd.DataFrame(dict(dataset=names, is_leaked=[labels[n] for n in names], num_samples=50)).to_csv(
            folder / "summary.csv", index=False)
        pd.DataFrame([dict(dataset=n, epoch=e, loss=loss[i, e], grad_norm=grad[i, e], weight_shift=ws[i, e])
                      for i, n in enumerate(names) for e in range(11)]).to_csv(folder / "epoch_metrics.csv", index=False)
    return root


def test_labels():
    assert LABELS.drop(columns="dataset").sum().to_dict() == dict(
        chronos=19, kairos=117, moirai1=132, moirai2=117, timesfm=12, tirex=19)
    for model in ("chronos", "kairos", "moirai2", "timesfm", "tirex"):
        for name, label in load_labels(model).items():
            assert derive_label(model, name) == label, (model, name)


def test_missing_lotsa_is_not_silently_clean(monkeypatch):
    monkeypatch.delenv("LOTSA_DATA_ROOT", raising=False)
    with pytest.raises(FileNotFoundError):
        derive_label("moirai1", "electricity/H")


@pytest.mark.parametrize("model", C.CANDIDATES)
def test_splits(model):
    names, y = LABELS["dataset"].tolist(), LABELS[model].to_numpy()
    splits = make_splits(names, y)
    assert len(splits) == C.N_REPEATS
    units = [set(u) for u in build_units(names, y)[0]]
    for calib, test in splits:
        assert sorted([*calib, *test]) == list(range(len(names)))
        assert set(y[calib]) == set(y[test]) == {0, 1}
        assert not any(u & set(calib) and u & set(test) for u in units)


def test_family():
    assert family("electricity/H") == family("electricity/W") == "electricity"
    assert family("pretrain/a") != family("pretrain/b")


def test_feature_layout(traces):
    cands = {k: load_traces(traces, s) for k, s in C.CANDIDATES.items()}
    refs = {k: {r: load_traces(traces, s, c.datasets) for r, s in C.REFERENCES.items()} for k, c in cands.items()}
    f = build_features(cands, refs)
    assert len(f.names) == 55 and all(x.shape == (137, 11, 55) for x in f.tensors.values())
    assert {"stat:d_drop", "stat:d_eff", "stat:inter_ld", "stat:r_drop"}.isdisjoint(f.names)


def test_incomplete_trace_raises(traces, tmp_path):
    spec = C.CANDIDATES["chronos"]
    (tmp_path / spec.out_dir).mkdir()
    for name in ("summary", "epoch_metrics"):
        df = pd.read_csv(traces / spec.out_dir / f"{name}.csv")
        df.iloc[:-1].to_csv(tmp_path / spec.out_dir / f"{name}.csv", index=False)
    pd.read_csv(traces / spec.out_dir / "summary.csv").to_csv(tmp_path / spec.out_dir / "summary.csv", index=False)
    with pytest.raises(ValueError):
        load_traces(tmp_path, spec)


def test_fp_threshold():
    y, s = np.array([0, 0, 0, 1, 1]), np.array([0.1, 0.5, 0.9, 0.95, 0.2])
    for k in range(3):
        assert ((s > fp_threshold(y, s, k)) & (y == 0)).sum() == k


def test_metrics_match_sklearn():
    from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef

    rng = np.random.default_rng(1)
    y, s = rng.integers(0, 2, 60), rng.random(60)
    m = metrics(y, s > 0.4, s)
    assert m["mcc"] == pytest.approx(matthews_corrcoef(y, s > 0.4))
    assert m["macro_f1"] == pytest.approx(f1_score(y, s > 0.4, average="macro"))
    assert m["balanced_acc"] == pytest.approx(balanced_accuracy_score(y, s > 0.4))


def test_test_labels_do_not_affect_selection():
    """Flipping test labels may change metrics, never the scorer, epoch or threshold."""
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(40, 11, 3)), np.tile([0, 1], 20)
    calib, test = np.arange(30), np.arange(30, 40)
    flipped = y.copy()
    flipped[test] = 1 - flipped[test]
    a, b = (score_histgb(x, lab, calib, test)[0] for lab in (y, flipped))
    assert (a["selected_epoch"], a["tau"]) == (b["selected_epoch"], b["tau"])


def test_audit_cli(traces, tmp_path):
    subprocess.run([sys.executable, str(ROOT / "run_audit.py"), "--traces", str(traces), "--out", str(tmp_path),
                    "--candidates", "chronos", "--probe-lengths", "1", "--workers", "2"],
                   check=True, capture_output=True, text=True)
    table = pd.read_csv(tmp_path / "summary.csv")
    assert len(table) == 13 and (table["splits_per_candidate"] == 30).all()
