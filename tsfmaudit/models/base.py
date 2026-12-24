"""Common probe interface and fail-closed checks."""
from __future__ import annotations

import math

import torch
from torch import nn

from .. import config as C


class ProbeModel(nn.Module):
    """A forecaster probed with MSE on z-scored windows.

    Subclasses implement :meth:`predict` and list the modules that must receive
    gradient in :meth:`required_blocks`. Any failure raises: there is no pooling
    fallback and no batch is ever skipped, so a disconnected backbone cannot
    silently produce a plausible-looking trace.
    """

    def predict(self, context, mean, std):
        raise NotImplementedError

    def required_blocks(self) -> dict[str, nn.Module]:
        return {"model": self}

    def forward(self, context, mean, std):
        if context.ndim != 2 or context.shape[1] != C.CONTEXT_LENGTH or not torch.isfinite(context).all():
            raise ValueError(f"expected finite [batch, {C.CONTEXT_LENGTH}] context")
        pred = self.predict(context, mean, std)
        if pred.shape != (context.shape[0], C.PRED_LENGTH) or not torch.isfinite(pred).all():
            raise FloatingPointError(f"invalid prediction from {type(self).__name__}")
        return pred

    def check_gradients(self) -> dict[str, float]:
        """Gradient norm of every required block; raises if one is disconnected."""
        norms = {}
        for name, block in self.required_blocks().items():
            grads = [p.grad for p in block.parameters() if p.grad is not None]
            norm = math.sqrt(sum(float(g.detach().double().square().sum()) for g in grads))
            if not math.isfinite(norm) or norm <= 0:
                raise RuntimeError(f"{type(self).__name__}: no finite gradient reached '{name}'")
            norms[name] = norm
        return norms
