from __future__ import annotations

import numpy as np


def make_time_point_block_mask(
    length: int,
    channels: int,
    missing_ratio: float,
    block_length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create a synchronized block mask with an exact missing-point ratio."""
    if length <= 0 or channels <= 0:
        raise ValueError("mask length and channels must be positive")
    if not 0.0 < missing_ratio < 1.0:
        raise ValueError("missing_ratio must be in (0, 1)")
    if block_length <= 0:
        raise ValueError("block_length must be positive")

    target_missing = min(length - 1, max(1, round(length * missing_ratio)))
    missing = np.zeros(length, dtype=bool)
    attempts = 0
    while int(missing.sum()) < target_missing:
        remaining = target_missing - int(missing.sum())
        width = min(block_length, remaining, length)
        start = int(rng.integers(0, max(1, length - width + 1)))
        candidates = np.arange(start, start + width)
        candidates = candidates[~missing[candidates]]
        missing[candidates[:remaining]] = True
        attempts += 1
        if attempts > length * 10:
            available = np.flatnonzero(~missing)
            missing[rng.choice(available, size=remaining, replace=False)] = True
            break
    return np.repeat((~missing)[:, None], channels, axis=1)


def make_observation_mask(
    shape: tuple[int, int],
    mode: str,
    ratio: float,
    rng: np.random.Generator,
    block_length: int = 8,
) -> np.ndarray:
    """Return a boolean mask where True denotes an observed value."""
    length, channels = shape
    if mode == "none" or ratio <= 0:
        return np.ones(shape, dtype=bool)
    if not 0 < ratio < 1:
        raise ValueError("missing ratio must be in (0, 1)")

    if mode == "time_point_block":
        return make_time_point_block_mask(length, channels, ratio, block_length, rng)
    raise ValueError(f"unsupported masking mode: {mode}")


def interpolate_missing(values: np.ndarray, observed: np.ndarray) -> np.ndarray:
    filled = values.copy()
    positions = np.arange(values.shape[0])
    for channel in range(values.shape[1]):
        known = observed[:, channel]
        if known.sum() == 0:
            filled[:, channel] = 0.0
        elif known.sum() == 1:
            filled[:, channel] = values[known, channel][0]
        else:
            filled[:, channel] = np.interp(
                positions,
                positions[known],
                values[known, channel],
            )
    return filled.astype(np.float32)
