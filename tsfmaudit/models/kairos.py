"""Kairos encoder + linear readout, with two guards on upstream behaviour.

* ``_TrainOnlyGate``: the upstream router updates its load-balancing bias on every
  forward call, including evaluation. Here it adapts in training mode only.
* ``_stable_rotary``: the instance-wise rotary phase can overflow float32
  (``pretrain/uber_tlc_daily``). It is recomputed in float64 only when it does.

Both are adapted from Kairos (https://github.com/foundation-model-research/Kairos,
Apache License 2.0) and modified as described: ``_TrainOnlyGate`` from ``Gate`` in
``tsfm/model/kairos/moe.py``, ``_stable_rotary`` from ``InstanceWiseRotaryEmbedding``
in ``tsfm/model/kairos/tunable_rope_utils.py``.
"""
import types

import torch
from torch import nn

from .. import config as C
from . import add_repo
from .base import ProbeModel


class _TrainOnlyGate(nn.Module):  # adapted from Kairos (Apache-2.0), modified
    def forward(self, x):
        scores = nn.functional.linear(torch.nan_to_num(x, nan=0.0), self.weight)
        scores = (scores + self.bias).softmax(dim=-1, dtype=torch.float32)
        indices = torch.topk(scores, self.topk, dim=-1)[1]
        weights = scores.gather(1, indices)
        weights = weights / weights.sum(dim=-1, keepdim=True) * self.route_scale
        if self.training:
            sums = torch.bincount(indices.reshape(-1), weights=weights.reshape(-1), minlength=self.bias.size(0))
            total = sums.sum()
            target = self.target_dist.to(device=x.device, dtype=sums.dtype)
            with torch.no_grad():
                self.bias.add_(self.update_bias_rate * ((target * total - sums) / total))
        return weights.type_as(x), indices


def _finite(*tensors) -> bool:
    return all(torch.isfinite(t).all() for t in tensors)


def _stable_rotary(self, xq, xk, s_features):  # adapted from Kairos (Apache-2.0), modified
    native = self._native_forward(xq, xk, s_features)
    if _finite(*native):
        return native
    if self.scale_method != "log":
        raise RuntimeError("unsupported rotary scale method")
    gamma, beta = self.instance_wise_param_net(s_features)
    logs = gamma * self.log_freqs + beta
    freqs = torch.exp(logs)
    freqs = freqs.double() if _finite(freqs) else torch.exp(logs.double())

    def rotate(x):
        batch, heads, length, dim = x.shape
        positions = torch.arange(length, device=x.device, dtype=torch.float64)
        phase = torch.einsum("l,bd->bld", positions, freqs).repeat_interleave(heads, dim=0)
        if not _finite(phase):
            raise FloatingPointError("rotary phase exceeds float64 range")
        unit = torch.polar(torch.ones_like(phase), phase)
        z = torch.view_as_complex(x.double().reshape(batch * heads, length, dim // 2, 2).contiguous())
        return torch.view_as_real(z * unit).flatten(2).reshape(batch, heads, length, dim).to(x.dtype)

    recovered = rotate(xq), rotate(xk)
    if not _finite(*recovered):
        raise FloatingPointError("non-finite float64 rotary result")
    if not torch.is_grad_enabled():  # keep native values for unaffected examples
        ok = torch.isfinite(native[0]).flatten(1).all(1) & torch.isfinite(native[1]).flatten(1).all(1)
        recovered = tuple(torch.where(ok[:, None, None, None], a, b) for a, b in zip(native, recovered))
    return recovered


class KairosProbe(ProbeModel):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.pred_head = nn.Linear(int(getattr(backbone.config, "hidden_size", 512)), C.PRED_LENGTH)
        backbone.patch.moe.gate.__class__ = _TrainOnlyGate
        rotary = [m for m in backbone.modules() if type(m).__name__ == "InstanceWiseRotaryEmbedding"]
        if not rotary:
            raise RuntimeError("Kairos rotary modules not found; upstream layout changed")
        for m in rotary:
            m._native_forward = m.forward
            m.forward = types.MethodType(_stable_rotary, m)

    @classmethod
    def load(cls, checkpoint, device):
        add_repo("KAIROS_REPO")
        try:
            from Kairos.tsfm.model.kairos import AutoModel
        except ImportError:
            try:
                from tsfm.model.kairos import AutoModel
            except ImportError:
                from kairos_pipeline.model import AutoModel
        return cls(AutoModel.from_pretrained(checkpoint, trust_remote_code=True))

    def predict(self, context, mean, std):
        out = self.backbone.encode(context=context, mask=torch.ones_like(context, dtype=torch.bool),
                                   output_attentions=False)
        return self.pred_head(out[0][:, -1, :])

    def required_blocks(self):
        return {"in_proj": self.backbone.input_patch_embedding, "encoder": self.backbone.encoder,
                "pred_head": self.pred_head}
