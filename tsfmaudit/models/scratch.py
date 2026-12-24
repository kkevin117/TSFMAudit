"""Randomly initialised references: ScratchCNN and ScratchTransformer."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .. import config as C
from .base import ProbeModel


class ScratchCNN(ProbeModel):
    def __init__(self, d_model: int = 128):
        super().__init__()
        self.conv1 = nn.Conv1d(1, d_model, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(d_model)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(d_model)
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(d_model)
        self.proj = nn.Linear(d_model * 2, C.PRED_LENGTH)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def predict(self, context, mean, std):
        x = context.unsqueeze(1)
        for conv, bn in ((self.conv1, self.bn1), (self.conv2, self.bn2), (self.conv3, self.bn3)):
            x = F.relu(bn(conv(x)))
        return self.proj(torch.cat([x.mean(dim=2), x.max(dim=2).values], dim=1))


class ScratchTransformer(ProbeModel):
    def __init__(self, d_model: int = 128, heads: int = 4, layers: int = 3,
                 dropout: float = 0.1, patch_size: int = 16):
        super().__init__()
        self.patch_size = patch_size
        n = C.CONTEXT_LENGTH // patch_size
        self.patch_embed = nn.Linear(patch_size, d_model)
        position = torch.arange(n + 1, dtype=torch.float).unsqueeze(1)
        freq = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(n + 1, d_model)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(position * freq), torch.cos(position * freq)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.pos_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=heads, dim_feedforward=d_model * 4,
                                           dropout=dropout, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Sequential(nn.Linear(d_model * n, d_model * 2), nn.GELU(),
                                         nn.Dropout(dropout), nn.Linear(d_model * 2, C.PRED_LENGTH))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def predict(self, context, mean, std):
        x = self.patch_embed(context.view(len(context), -1, self.patch_size))
        x = self.encoder(self.pos_dropout(x + self.pe[:, :x.size(1)]))
        return self.output_proj(self.norm(x).reshape(len(context), -1))
