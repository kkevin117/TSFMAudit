"""TiRex xLSTM blocks + linear readout."""
import torch
from torch import nn
from torch.nn import functional as F

from .. import config as C
from . import add_repo
from .base import ProbeModel


class TiRexProbe(ProbeModel):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        block_config = getattr(backbone.blocks[0], "config", None)
        self.pred_head = nn.Linear(getattr(block_config, "embedding_dim", None) or 512, C.PRED_LENGTH)
        config = getattr(backbone, "config", None)
        self.patch_size = getattr(config, "input_patch_size", 32)
        self.nan_mask_value = getattr(config, "nan_mask_value", 0.0)

    @classmethod
    def load(cls, checkpoint, device):
        add_repo("TIREX_REPO", "src")
        from tirex import load_model

        return cls(load_model(checkpoint, device=str(device)))

    def predict(self, context, mean, std):
        pad = -context.shape[1] % self.patch_size
        if pad:
            context = F.pad(context, (pad, 0), mode="replicate")
        tokens, _ = self.backbone.tokenizer.input_transform(context)
        observed = (~torch.isnan(tokens)).to(tokens.dtype)
        tokens = torch.nan_to_num(tokens, nan=self.nan_mask_value)
        hidden = self.backbone.input_patch_embedding(torch.cat((tokens, observed), dim=2))
        for block in self.backbone.blocks:
            hidden = block(hidden)
        return self.pred_head(self.backbone.out_norm(hidden)[:, -1, :])

    def required_blocks(self):
        return {"in_proj": self.backbone.input_patch_embedding, "encoder": self.backbone.blocks,
                "pred_head": self.pred_head}
