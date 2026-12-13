from __future__ import annotations

import torch


def masked_regression_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float]:
    count = mask.sum()
    if count.item() == 0:
        return {"mse": 0.0, "mae": 0.0, "count": 0.0}
    error = (prediction - target) * mask
    return {
        "mse": float(error.square().sum().div(count).item()),
        "mae": float(error.abs().sum().div(count).item()),
        "count": float(count.item()),
    }


def per_channel_masked_regression_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> list[dict[str, float]]:
    """Return channel-wise masked metrics without mixing channel scales."""
    if prediction.shape != target.shape or prediction.shape != mask.shape:
        raise ValueError("prediction, target, and mask must have matching shapes")
    if prediction.ndim < 2:
        raise ValueError("masked channel metrics require a channel dimension")
    reduce_dims = tuple(range(prediction.ndim - 1))
    count = mask.sum(dim=reduce_dims)
    error = (prediction - target) * mask
    sse = error.square().sum(dim=reduce_dims)
    sae = error.abs().sum(dim=reduce_dims)
    results = []
    for index in range(error.shape[-1]):
        channel_count = float(count[index].item())
        if channel_count == 0.0:
            results.append({"mse": 0.0, "mae": 0.0, "count": 0.0})
        else:
            results.append(
                {
                    "mse": float((sse[index] / count[index]).item()),
                    "mae": float((sae[index] / count[index]).item()),
                    "count": channel_count,
                }
            )
    return results
