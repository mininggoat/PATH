"""Channel-local Gaussian history adaptation and reproducible Monte Carlo forecasts."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .channel_encoder import ChannelLocalEncoder

# Fixed SHA-256 domain bytes for the paper's random draws. Changing these
# bytes changes all sampled histories, even with the same sampling seed.
SAMPLING_DOMAIN = bytes.fromhex("736368656d655f655f6e6f6973655f76312f")


def settings(config):
    result = config["probabilistic_history"]
    for key in ("rank", "train_samples", "eval_samples", "forecast_batch_size", "sampling_seed"):
        value = result[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < (0 if key in {"rank", "sampling_seed"} else 1)
        ):
            raise ValueError(
                f"probabilistic_history.{key} must be a valid non-negative/positive integer"
            )
    if not 0 < result["min_std"] < result["initial_std"] < result["max_std"]:
        raise ValueError("require 0 < min_std < initial_std < max_std")
    if (
        not math.isfinite(result["max_std"])
        or not math.isfinite(result["max_factor_norm"])
        or result["max_factor_norm"] <= 0
    ):
        raise ValueError("Gaussian scale limits must be finite and positive")
    if not math.isfinite(result["nll_weight"]) or result["nll_weight"] < 0:
        raise ValueError("nll_weight must be finite and non-negative")
    return result


@dataclass
class GaussianHistory:
    mean: torch.Tensor  # [B,L,C], observed values already restored
    diagonal: torch.Tensor  # standard deviation [B,L,C]
    factors: torch.Tensor  # [B,L,C,R]
    missing: torch.Tensor
    correction: torch.Tensor  # mean correction, only on missing entries

    def nll_per_window_channel(self, target):
        """Exact missing-position joint Gaussian NLL, normalized by missing count.

        Woodbury and the determinant lemma require only RxR solves. Observed
        values contribute neither residuals, determinants nor normalizing terms.
        """
        m = self.missing.transpose(1, 2)
        error = (target - self.mean).transpose(1, 2) * m
        variance = self.diagonal.transpose(1, 2).square()
        precision = m / variance
        u = self.factors.permute(0, 2, 1, 3) * m.unsqueeze(-1)
        quad = (error.square() * precision).sum(-1)
        logdet = (variance.log() * m).sum(-1)
        rank = u.shape[-1]
        if rank:
            weighted = u * precision.unsqueeze(-1)
            middle = (
                torch.eye(rank, device=u.device, dtype=u.dtype) + u.transpose(-1, -2) @ weighted
            )
            chol = torch.linalg.cholesky(middle)
            projected = (weighted * error.unsqueeze(-1)).sum(-2).unsqueeze(-1)
            quad = quad - (projected * torch.cholesky_solve(projected, chol)).sum((-2, -1))
            logdet = logdet + 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        count = m.sum(-1)
        value = 0.5 * (quad + logdet + count * math.log(2 * math.pi)) / count.clamp_min(1)
        return value, count > 0

    def nll(self, target):
        value, active = self.nll_per_window_channel(target)
        return (value * active).sum() / active.sum().clamp_min(1)

    def sample(self, starts, *, count, seed, split, epoch=0):
        """IID draws keyed by absolute window, channel and draw; K-prefix stable.

        Noise is generated on CPU independently of batch order, device and global
        RNG. Training uses epoch-specific keys; evaluation uses a fixed epoch.
        Model numerical roundoff may still differ between devices/batch sizes.
        """
        if count < 1:
            raise ValueError("sample count must be positive")
        mean = self.mean
        batch, length, channels = self.mean.shape
        if len(starts) != batch:
            raise ValueError("one absolute window start is required per history")
        rank = self.factors.shape[-1]
        noise = np.empty((batch, count, channels, length + rank), dtype=np.float32)
        prefix = hashlib.sha256(SAMPLING_DOMAIN)
        prefix.update(f"{seed}/{split}/{epoch}/".encode("ascii"))
        for row, start in enumerate(torch.as_tensor(starts).detach().cpu().tolist()):
            for channel in range(channels):
                for draw in range(count):
                    key = prefix.copy()
                    key.update(f"{start}/{channel}/{draw}".encode("ascii"))
                    local_seed = int.from_bytes(key.digest()[:8], "little")
                    noise[row, draw, channel] = np.random.default_rng(local_seed).standard_normal(
                        length + rank
                    )
        noise = torch.from_numpy(noise).to(device=self.mean.device, dtype=self.mean.dtype)
        eps = noise[..., :length].permute(0, 1, 3, 2)
        delta = self.diagonal[:, None] * eps
        if rank:
            delta = delta + torch.einsum("blcr,bkcr->bklc", self.factors, noise[..., length:])
        # No clipping: a clipped draw would no longer have the density scored by NLL.
        return mean[:, None] + delta * self.missing[:, None]


class ProbabilisticChannelLocalImputer(ChannelLocalEncoder):
    def __init__(self, *, distribution_settings, **kwargs):
        super().__init__(**kwargs)
        self.settings = distribution_settings
        width = self.input_projection.out_features
        self.scale_head = nn.Linear(width, 1)
        rank = self.settings["rank"]
        self.factor_head = nn.Linear(width, rank) if rank else None
        nn.init.zeros_(self.scale_head.weight)
        p = (self.settings["initial_std"] - self.settings["min_std"]) / (
            self.settings["max_std"] - self.settings["min_std"]
        )
        nn.init.constant_(self.scale_head.bias, math.log(p / (1 - p)))
        if self.factor_head is not None:
            # A zero factor matrix has zero NLL covariance gradient.
            nn.init.normal_(self.factor_head.weight, std=0.005)
            nn.init.zeros_(self.factor_head.bias)

    def distribution(self, observed, base, mask, gap):
        hidden = self.encode(observed, base, mask, gap)
        batch, length, channels = observed.shape
        mean, correction = self.mean_and_correction(hidden, observed, base, mask)
        diagonal = self.settings["min_std"] + (
            self.settings["max_std"] - self.settings["min_std"]
        ) * torch.sigmoid(self.scale_head(hidden))
        diagonal = diagonal.reshape(batch, channels, length).transpose(1, 2)
        if self.factor_head is None:
            factors = mean.new_empty(batch, length, channels, 0)
        else:
            raw = self.factor_head(hidden)
            raw = (
                self.settings["max_factor_norm"]
                * raw
                / (1 + raw.square().sum(-1, keepdim=True)).sqrt()
            )
            factors = raw.reshape(batch, channels, length, -1).permute(0, 2, 1, 3)
        return GaussianHistory(mean, diagonal, factors, 1 - mask, correction)


def forecast_samples(backbone, histories, horizon, *, batch_size, checkpoint_grad):
    """Average predictions over histories, retaining gradients through the backbone."""
    if histories.ndim not in {3, 4}:
        raise ValueError("histories must be [B,L,C] or [B,K,L,C]")
    shape = histories.shape
    flat = histories.reshape(-1, *shape[-2:])
    parts = []
    for chunk in flat.split(batch_size):
        if checkpoint_grad and torch.is_grad_enabled() and chunk.requires_grad:
            value = checkpoint(lambda x: backbone.forecast(x, horizon), chunk, use_reentrant=False)
        else:
            value = backbone.forecast(chunk, horizon)
        parts.append(value)
    result = torch.cat(parts)
    if len(shape) == 4:
        return result.reshape(shape[0], shape[1], horizon, shape[-1]).mean(1)
    return result
