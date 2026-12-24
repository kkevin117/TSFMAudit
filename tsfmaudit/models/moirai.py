"""Moirai-1 / Moirai-2 encoder + linear readout.

Both run the native scaler, input projection, attention mask and encoder. Only
the readout is new: this is an encoder probe, not Moirai's distribution head.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .. import config as C
from .base import ProbeModel


class _MoiraiProbe(ProbeModel):
    def __init__(self, module, patch_size: int):
        super().__init__()
        if C.CONTEXT_LENGTH % patch_size:
            raise ValueError("context length must be a multiple of the patch size")
        self.module = module
        self.patch_size = patch_size
        self.pred_head = nn.Linear(int(module.d_model), C.PRED_LENGTH)

    def _ids(self, context):
        batch, n = context.shape[0], C.CONTEXT_LENGTH // self.patch_size
        sample_id = torch.ones((batch, n), dtype=torch.long, device=context.device)
        time_id = torch.arange(n, device=context.device).expand(batch, -1)
        return sample_id, time_id, torch.zeros_like(sample_id)

    def required_blocks(self):
        return {"in_proj": self.module.in_proj, "encoder": self.module.encoder, "pred_head": self.pred_head}


class Moirai1Probe(_MoiraiProbe):
    def __init__(self, module, patch_size: int = 32):
        super().__init__(module, patch_size)
        module.param_proj.requires_grad_(False)
        module.mask_encoding.requires_grad_(False)

    @classmethod
    def load(cls, checkpoint, device):
        from uni2ts.model.moirai import MoiraiModule

        return cls(MoiraiModule.from_pretrained(checkpoint))

    def predict(self, context, mean, std):
        from uni2ts.common.torch_util import packed_attention_mask

        sample_id, time_id, var_id = self._ids(context)
        patches = context.reshape(context.shape[0], -1, self.patch_size)
        pad = (0, max(self.module.patch_sizes) - self.patch_size)
        target = F.pad(patches, pad)
        observed = F.pad(torch.ones_like(patches, dtype=torch.bool), pad, value=False)
        loc, scale = self.module.scaler(target, observed, sample_id, var_id)
        tokens = self.module.in_proj((target - loc) / scale, torch.full_like(sample_id, self.patch_size))
        hidden = self.module.encoder(tokens, packed_attention_mask(sample_id), time_id=time_id, var_id=var_id)
        return self.pred_head(hidden[:, -1, :])


class Moirai2Probe(_MoiraiProbe):
    def __init__(self, module):
        super().__init__(module, int(module.patch_size))
        module.out_proj.requires_grad_(False)

    @classmethod
    def load(cls, checkpoint, device):
        from uni2ts.model.moirai2 import Moirai2Module

        return cls(Moirai2Module.from_pretrained(checkpoint))

    def predict(self, context, mean, std):
        from uni2ts.common.torch_util import packed_causal_attention_mask

        sample_id, time_id, var_id = self._ids(context)
        target = context.reshape(context.shape[0], -1, self.patch_size)
        observed = torch.ones_like(target, dtype=torch.bool)
        loc, scale = self.module.scaler(target, observed, sample_id, var_id)
        tokens = self.module.in_proj(torch.cat([(target - loc) / scale, observed.to(torch.float32)], dim=-1))
        hidden = self.module.encoder(
            tokens, packed_causal_attention_mask(sample_id, time_id), time_id=time_id, var_id=var_id)
        return self.pred_head(hidden[:, -1, :])
