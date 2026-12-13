from __future__ import annotations

import torch
from torch import nn


class ChannelLocalEncoder(nn.Module):
    """Temporal encoder and mean head for the probabilistic imputer that never mixes information across channels."""

    def __init__(
        self,
        channels: int,
        context_length: int,
        d_model: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        feedforward: int = 128,
        dropout: float = 0.15,
        kernels: tuple[int, ...] = (3, 7, 15),
        max_correction: float = 2.0,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.context_length = int(context_length)
        self.max_correction = float(max_correction)
        input_features = 4
        self.input_projection = nn.Linear(input_features, d_model)
        self.position_embedding = nn.Parameter(torch.zeros(1, context_length, d_model))
        self.channel_embedding = nn.Parameter(torch.zeros(channels, d_model))
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        d_model,
                        d_model,
                        kernel_size=kernel,
                        padding=kernel // 2,
                        groups=d_model,
                    ),
                    nn.GELU(),
                    nn.Conv1d(d_model, d_model, kernel_size=1),
                )
                for kernel in kernels
            ]
        )
        self.branch_gate = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, len(kernels)))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.correction_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        nn.init.normal_(self.position_embedding, std=0.02)
        nn.init.normal_(self.channel_embedding, std=0.02)
        nn.init.zeros_(self.correction_head[-1].weight)
        nn.init.zeros_(self.correction_head[-1].bias)

    def encode(
        self,
        observed_values: torch.Tensor,
        filled_values: torch.Tensor,
        observed_mask: torch.Tensor,
        time_gap: torch.Tensor,
    ) -> torch.Tensor:
        if observed_values.ndim != 3 or observed_values.shape[-1] != self.channels:
            raise ValueError(f"expected channel-last input with {self.channels} channels")
        if not (
            observed_values.shape == filled_values.shape == observed_mask.shape == time_gap.shape
        ):
            raise ValueError("all imputer inputs must have the same shape")
        batch, length, channels = observed_values.shape
        if length > self.context_length:
            raise ValueError(
                f"input length {length} exceeds configured context {self.context_length}"
            )
        feature_values = [observed_values, filled_values, observed_mask, time_gap]
        features = torch.stack(feature_values, dim=-1)
        features = features.permute(0, 2, 1, 3).reshape(
            batch * channels, length, len(feature_values)
        )
        channel_ids = torch.arange(channels, device=features.device)
        channel_embedding = self.channel_embedding[channel_ids]
        channel_embedding = (
            channel_embedding.unsqueeze(0)
            .expand(batch, channels, -1)
            .reshape(batch * channels, 1, -1)
        )
        hidden = (
            self.input_projection(features)
            + self.position_embedding[:, :length]
            + channel_embedding
        )
        branch_input = hidden.transpose(1, 2)
        branches = [branch(branch_input).transpose(1, 2) for branch in self.branches]
        weights = torch.softmax(self.branch_gate(hidden.mean(dim=1)), dim=-1)
        mixed = sum(
            weights[:, index].view(-1, 1, 1) * branch for index, branch in enumerate(branches)
        )
        encoded = self.encoder(hidden + mixed)
        return encoded

    def mean_and_correction(self, hidden, observed, base, mask):
        batch, length, channels = observed.shape
        correction = self.max_correction * torch.tanh(self.correction_head(hidden))
        correction = correction.reshape(batch, channels, length).transpose(1, 2) * (1 - mask)
        return torch.where(mask.bool(), observed, base + correction), correction

    def forward(self, observed, base, mask, gap):
        hidden = self.encode(observed, base, mask, gap)
        return self.mean_and_correction(hidden, observed, base, mask)
