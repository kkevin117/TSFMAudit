"""TimesFM 2.0 with its native point forecast.

The decoder is fed raw-scale context, as in pretraining, and its forecast is
mapped back to the shared z-scored space before the loss.
"""
import torch

from .. import config as C
from .base import ProbeModel


class TimesFMProbe(ProbeModel):
    def __init__(self, backbone, hidden_dim: int = 1280):
        super().__init__()
        self.backbone = backbone
        # Unused by predict(). Kept so parameters and RNG use match the released traces.
        self.pred_head = torch.nn.Linear(hidden_dim, C.PRED_LENGTH)

    @classmethod
    def load(cls, checkpoint, device):
        import timesfm

        model = timesfm.TimesFm(
            hparams=timesfm.TimesFmHparams(
                backend="cpu" if torch.device(device).type == "cpu" else "gpu",
                per_core_batch_size=32, horizon_len=C.PRED_LENGTH, num_layers=50,
                context_len=2048, use_positional_embedding=False),
            checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id=checkpoint))
        return cls(model._model)

    def predict(self, context, mean, std):
        mean, std = mean.view(-1, 1), std.view(-1, 1)
        raw = context * std + mean
        freq = torch.zeros(len(raw), 1, dtype=torch.long, device=raw.device)
        out = self.backbone(raw, torch.zeros_like(raw), freq)
        return (out[:, -1, :C.PRED_LENGTH, 0] - mean) / std

    def required_blocks(self):
        return {"in_proj": self.backbone.input_ff_layer, "encoder": self.backbone.stacked_transformer}
