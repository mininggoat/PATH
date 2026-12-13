from __future__ import annotations

import torch
from torch import nn

from .vendor.configuration_time_moe import TimeMoeConfig
from .vendor.modeling_time_moe import TimeMoeForPrediction


class SmallTimeMoeBackbone(nn.Module):
    """Train-from-scratch wrapper around the bundled Time-MoE implementation.

    Each channel is forecast as a univariate sequence.
    """

    def __init__(self, model_config: dict) -> None:
        super().__init__()
        config = TimeMoeConfig(
            input_size=1,
            hidden_size=int(model_config.get("hidden_size", 128)),
            intermediate_size=int(model_config.get("intermediate_size", 512)),
            horizon_lengths=list(model_config.get("horizon_lengths", [1, 8, 32, 64])),
            num_hidden_layers=int(model_config.get("num_hidden_layers", 4)),
            num_attention_heads=int(model_config.get("num_attention_heads", 4)),
            num_key_value_heads=int(
                model_config.get("num_key_value_heads", model_config.get("num_attention_heads", 4))
            ),
            num_experts_per_tok=int(model_config.get("num_experts_per_tok", 2)),
            num_experts=int(model_config.get("num_experts", 4)),
            max_position_embeddings=int(model_config.get("max_position_embeddings", 2048)),
            router_aux_loss_factor=float(model_config.get("router_aux_loss_factor", 0.02)),
            attention_dropout=float(model_config.get("attention_dropout", 0.0)),
            use_cache=False,
            use_dense=False,
            apply_aux_loss=True,
        )
        self.model = TimeMoeForPrediction(config)

    @staticmethod
    def _flatten_channels(values: torch.Tensor) -> torch.Tensor:
        batch, length, channels = values.shape
        return values.permute(0, 2, 1).reshape(batch * channels, length)

    @staticmethod
    def _restore_channels(values: torch.Tensor, batch: int, channels: int) -> torch.Tensor:
        return values.reshape(batch, channels, -1).permute(0, 2, 1).contiguous()

    def training_loss(
        self,
        context: torch.Tensor,
        future: torch.Tensor,
        future_observed_mask: torch.Tensor,
    ) -> torch.Tensor:
        full = torch.cat([context, future], dim=1)
        flat = self._flatten_channels(full)
        input_ids = flat[:, :-1]
        labels = flat[:, 1:]
        loss_masks = torch.zeros_like(labels)
        first_future_label = context.shape[1] - 1
        loss_masks[:, first_future_label:] = self._flatten_channels(future_observed_mask)
        output = self.model(
            input_ids=input_ids,
            labels=labels,
            loss_masks=loss_masks,
            use_cache=False,
            return_dict=True,
        )
        return output.loss

    def forecast(self, context: torch.Tensor, prediction_length: int) -> torch.Tensor:
        if prediction_length < 1:
            raise ValueError("prediction_length must be positive")
        batch, _, channels = context.shape
        sequence = self._flatten_channels(context)
        generated = []
        remaining = prediction_length
        max_head = max(self.model.config.horizon_lengths)
        while remaining > 0:
            requested = min(max_head, remaining)
            output = self.model(
                # Upstream Time-MoE unsqueezes 2-D input_ids in place.
                input_ids=sequence.clone(),
                max_horizon_length=requested,
                use_cache=False,
                return_dict=True,
            )
            next_values = output.logits[:, -1, :]
            take = min(next_values.shape[-1], remaining)
            next_values = next_values[:, :take]
            generated.append(next_values)
            remaining -= take
            if remaining:
                sequence = torch.cat([sequence, next_values], dim=1)
        flat_forecast = torch.cat(generated, dim=1)
        return self._restore_channels(flat_forecast, batch, channels)
