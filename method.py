"""A small, untrained forward-pass illustration of SEMA-FDNet."""

import torch
from torch import nn
from torch.nn import functional as F


class MethodPreview(nn.Module):
    """Show how temporal features and a semantic prototype bank interact.

    The dimensions here are illustrative. Each row of the supplied attribute
    tensor describes one class. Inputs are already windowed and standardized.
    """

    def __init__(self, attributes, channels=8, width=16):
        super().__init__()
        if attributes.ndim != 2 or not torch.isfinite(attributes).all():
            raise ValueError("Expected a finite class-by-attribute matrix")
        self.register_buffer("attributes", attributes.detach().clone().float())
        self.input_map = nn.Linear(channels, width)
        self.time_map = nn.Linear(1, width)
        self.context = nn.TransformerEncoderLayer(
            width, nhead=2, dim_feedforward=2 * width, batch_first=True, dropout=0.0
        )
        self.local = nn.Sequential(
            nn.Conv1d(channels, width, kernel_size=3, padding=1), nn.GELU()
        )
        self.attention = nn.Linear(width, 1)
        self.fuse = nn.Sequential(nn.Linear(2 * width, width), nn.GELU())
        self.prototype_map = nn.Linear(attributes.size(1), width)
        self.semantic_map = nn.Linear(width, width)
        self.type_head = nn.Linear(width, attributes.size(0))
        self.sensor_head = nn.Linear(width, channels)
        self.onset_head = nn.Linear(width, 1)

    def forward(self, window):
        if window.ndim != 3 or window.shape[2] != self.input_map.in_features:
            raise ValueError("Expected [batch, time, channels]")
        if window.shape[1] < 2:
            raise ValueError("A window must contain at least two samples")

        t = torch.linspace(0, 1, window.size(1), device=window.device, dtype=window.dtype)
        tokens = self.input_map(window) + self.time_map(t[:, None])
        context = self.context(tokens).mean(dim=1)

        local = self.local(window.transpose(1, 2)).transpose(1, 2)
        weights = torch.softmax(self.attention(local), dim=1)
        detail = (local * weights).sum(dim=1)
        features = self.fuse(torch.cat((context, detail), dim=1))

        prototypes = F.normalize(self.prototype_map(self.attributes), dim=-1)
        query = F.normalize(self.semantic_map(features), dim=-1)
        similarity = query @ prototypes.T
        return {
            "type_logits": self.type_head(features) + similarity,
            "sensor_logits": self.sensor_head(features),
            "onset_fraction": self.onset_head(features).sigmoid().squeeze(-1),
            "prototype_similarity": similarity,
        }


def example():
    """Artificial tensors only. Probe shapes without fitting or loading weights."""
    torch.manual_seed(7)
    descriptors = torch.rand(6, 5)
    signals = torch.randn(2, 32, 8)
    model = MethodPreview(descriptors).eval()
    with torch.no_grad():
        return model(signals)


if __name__ == "__main__":
    for name, tensor in example().items():
        print(f"{name:24} {tuple(tensor.shape)}")
