"""Short fine-tuning probe: one (model, dataset) pair -> one training trace."""
from __future__ import annotations

import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from . import config as C
from .data import Windows
from .models.base import ProbeModel


def set_seed(seed: int = C.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def mink_fft_scores(residuals: np.ndarray) -> dict[str, float]:
    """TS-Min-K% baseline: mean residual energy in the top K% of the half spectrum."""
    half = residuals.shape[1] // 2
    energy = np.abs(np.fft.fft(residuals, axis=1)) ** 2
    return {f"mink_k{k}": float(energy[:, int(half * (1 - k / 100)):half].mean()) for k in C.FFT_K}


def grad_norm(model) -> float:
    return sum(p.grad.norm(2).item() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5


def weight_shift(initial: dict, current: dict) -> float:
    """L2 distance over the *whole* state dict, i.e. including the readout head and buffers."""
    return sum(((current[k].cpu().float() - v.float()) ** 2).sum().item() for k, v in initial.items()) ** 0.5


def clip_gradients(model, max_norm: float = C.MAX_GRAD_NORM) -> float:
    """``clip_grad_norm_`` that survives float32 overflow of the norm accumulation.

    Non-finite gradient *elements* still raise.
    """
    params = [p for p in model.parameters() if p.grad is not None]
    try:
        return float(torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True))
    except RuntimeError as error:
        if "non-finite" not in str(error):
            raise
        if any(not torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError("non-finite gradient elements") from error
        norm = torch.stack([p.grad.double().norm(2) for p in params]).norm(2)
        scale = torch.clamp(max_norm / (norm + 1e-6), max=1.0)
        for p in params:
            p.grad.copy_((p.grad.double() * scale).to(p.grad.dtype))
        return float(norm)


def _to(batch: dict, device) -> tuple:
    return tuple(batch[k].to(device) for k in ("context", "mean", "std", "target"))


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, np.ndarray]:
    """Mean per-sample MSE and the residual matrix."""
    model.eval()
    losses, residuals = [], []
    for batch in loader:
        context, mean, std, target = _to(batch, device)
        pred = model(context, mean, std)
        losses.extend(F.mse_loss(pred, target, reduction="none").mean(dim=1).cpu().tolist())
        residuals.append((target - pred).cpu().numpy())
    if len(losses) != len(loader.dataset) or not np.isfinite(losses).all():
        raise FloatingPointError("incomplete or non-finite evaluation")
    return float(np.mean(losses)), np.concatenate(residuals)


def run_probe(model: ProbeModel, initial: dict, windows: Windows, *, lr: float, device,
              epochs: int = C.PROBE_EPOCHS) -> dict:
    """Reset to ``initial``, fine-tune for ``epochs`` and return the trace.

    Evaluation goes through the shuffled training loader on purpose: it advances
    the RNG and therefore determines the batch order of the following epoch.
    """
    model.load_state_dict(initial, strict=True)
    set_seed()
    loader = DataLoader(windows, batch_size=C.BATCH_SIZE, shuffle=True, num_workers=0)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=lr, weight_decay=C.WEIGHT_DECAY)

    loss, residuals = evaluate(model, loader, device)
    trace = [dict(epoch=0, loss=loss, grad_norm=0.0, weight_shift=0.0)]
    first_grad_norm, block_grad_norms = None, None
    for epoch in range(1, epochs + 1):
        model.train()
        norms = []
        for batch in loader:
            context, mean, std, target = _to(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(context, mean, std), target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            loss.backward()
            if first_grad_norm is None:
                block_grad_norms = model.check_gradients()
                first_grad_norm = grad_norm(model)
            norms.append(clip_gradients(model))
            optimizer.step()
        loss, _ = evaluate(model, loader, device)
        trace.append(dict(epoch=epoch, loss=loss, grad_norm=float(np.mean(norms)),
                          weight_shift=weight_shift(initial, model.state_dict())))

    for name, block in model.required_blocks().items():
        prefix = next((n + "." for n, m in model.named_modules() if m is block and n), "")
        if all(torch.equal(v.cpu(), initial[prefix + k]) for k, v in block.state_dict().items()):
            raise RuntimeError(f"block '{name}' was never updated")

    final, _ = evaluate(model, loader, device)
    return dict(trace=trace, final_loss=final, first_batch_grad_norm=first_grad_norm,
                block_grad_norms=block_grad_norms, fft=mink_fft_scores(residuals))


def run_stat(windows: Windows, epochs: int = C.PROBE_EPOCHS) -> dict:
    """Constant trace of the training-free ETS reference."""
    from .models.stat import ets_forecast

    preds = np.stack([ets_forecast(c) for c in windows.context])
    loss = float(np.mean(np.mean((preds - windows.target) ** 2, axis=1)))
    trace = [dict(epoch=e, loss=loss, grad_norm=0.0, weight_shift=0.0) for e in range(epochs + 1)]
    return dict(trace=trace, final_loss=loss, first_batch_grad_norm=0.0, block_grad_norms={},
                fft=mink_fft_scores(windows.target - preds))
