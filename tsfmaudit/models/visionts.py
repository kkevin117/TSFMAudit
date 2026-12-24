"""VisionTS reference (ImageNet-pretrained MAE, never trained on time series)."""
import os

from .. import config as C
from .base import ProbeModel


class VisionTSProbe(ProbeModel):
    def __init__(self, model):
        super().__init__()
        self.backbone = model

    @classmethod
    def load(cls, checkpoint, device):
        from visionts import VisionTS

        model = VisionTS(os.environ.get("VISIONTS_ARCH", "mae_base"), finetune_type="full",
                         ckpt_dir=checkpoint).to(device)
        model.update_config(C.CONTEXT_LENGTH, C.PRED_LENGTH, periodicity=1)
        return cls(model)

    def predict(self, context, mean, std):
        return self.backbone(context.unsqueeze(-1)).squeeze(-1)
