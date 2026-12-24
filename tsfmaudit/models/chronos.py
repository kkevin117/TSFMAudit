"""Chronos-Bolt encoder + linear readout."""
from torch import nn

from .. import config as C
from .base import ProbeModel


class ChronosProbe(ProbeModel):
    def __init__(self, backbone):
        super().__init__()
        # Must be the torch module. The Chronos pipeline object is not an nn.Module,
        # so registering it would hide every backbone parameter from the optimizer.
        self.backbone = backbone
        self.pred_head = nn.Linear(int(backbone.config.d_model), C.PRED_LENGTH)

    @classmethod
    def load(cls, checkpoint, device):
        from chronos import BaseChronosPipeline

        return cls(BaseChronosPipeline.from_pretrained(checkpoint, device_map=str(device)).model)

    def predict(self, context, mean, std):
        hidden, *_ = self.backbone.encode(context)
        return self.pred_head(hidden[:, -1, :])

    def required_blocks(self):
        return {"in_proj": self.backbone.input_patch_embedding, "encoder": self.backbone.encoder,
                "pred_head": self.pred_head}
