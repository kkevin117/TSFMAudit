"""Data windows and the fail-closed probe on tiny CPU models."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pa = pytest.importorskip("pyarrow")

from tsfmaudit import config as C
from tsfmaudit import data
from tsfmaudit.models.base import ProbeModel
from tsfmaudit.models.scratch import ScratchCNN, ScratchTransformer
from tsfmaudit.probe import clip_gradients, mink_fft_scores, run_probe, set_seed


def make_windows(n=6):
    rng = np.random.default_rng(0)
    return data.Windows([np.sin(np.arange(160) / (3 + i)) + 0.1 * rng.normal(size=160) for i in range(n)])


def snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@pytest.mark.parametrize("cls", [ScratchCNN, ScratchTransformer])
def test_probe_is_repeatable(cls):
    set_seed()
    model = cls()
    initial = snapshot(model)
    a, b = (run_probe(model, initial, make_windows(), lr=1e-3, device="cpu", epochs=2) for _ in range(2))
    assert a["trace"] == b["trace"] and [t["epoch"] for t in a["trace"]] == [0, 1, 2]
    assert a["trace"][0]["weight_shift"] == 0 < a["trace"][2]["weight_shift"]


class Disconnected(ProbeModel):
    """A backbone that is registered but bypassed, as in the first release."""

    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Linear(C.CONTEXT_LENGTH, 8)
        self.pred_head = torch.nn.Linear(C.CONTEXT_LENGTH, C.PRED_LENGTH)

    def predict(self, context, mean, std):
        return self.pred_head(context)

    def required_blocks(self):
        return {"encoder": self.backbone, "pred_head": self.pred_head}


def test_bypassed_backbone_raises():
    model = Disconnected()
    with pytest.raises(RuntimeError, match="encoder"):
        run_probe(model, snapshot(model), make_windows(), lr=1e-3, device="cpu", epochs=1)


def test_nonfinite_prediction_raises():
    model = ScratchCNN().eval()
    torch.nn.init.constant_(model.proj.bias, float("nan"))
    with pytest.raises(FloatingPointError):
        model(torch.zeros(1, C.CONTEXT_LENGTH), None, None)


def test_clip_survives_norm_overflow_only():
    p = torch.nn.Parameter(torch.zeros(4))
    model = torch.nn.ParameterList([p])
    p.grad = torch.full((4,), 1e30)
    assert clip_gradients(model) == pytest.approx(2e30)
    assert p.grad.norm() == pytest.approx(1.0)
    p.grad = torch.tensor([1.0, float("inf"), 0, 0])
    with pytest.raises(FloatingPointError):
        clip_gradients(model)


def test_fft_scores_flag_high_frequency():
    t = np.arange(C.PRED_LENGTH)
    slow, fast = np.sin(2 * np.pi * t / 24)[None], np.cos(2 * np.pi * 11 * t / 24)[None]
    assert mink_fft_scores(fast)["mink_k10"] > 1 > mink_fft_scores(slow)["mink_k10"]


def test_loader_order_and_cleaning(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "GIFTEVAL_ROOT", tmp_path)
    folder = tmp_path / "toy"
    folder.mkdir()
    good = np.sin(np.arange(200.0))
    gap = good.copy()
    gap[5] = np.nan
    for name, rows in (("b.arrow", [good + 7]), ("a.arrow", [np.ones(200), good[:100], gap, good])):
        table = pa.table({"target": [r.tolist() for r in rows]})
        with pa.OSFile(str(folder / name), "wb") as f, pa.ipc.new_stream(f, table.schema) as w:
            w.write_table(table)
    series = data.load_series("toy")
    assert len(series) == 3 and all(np.isfinite(s).all() for s in series)
    assert series[2].mean() > 6  # b.arrow is read last
    assert len(data.load_series("toy", max_samples=1)) == 1


def test_manifest_covers_every_audited_dataset():
    from tsfmaudit.labels import load_labels

    assert list(data.window_manifest()) == list(load_labels("chronos"))
