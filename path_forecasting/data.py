from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .masking import interpolate_missing, make_observation_mask


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> Standardizer:
        mean = np.nanmean(values, axis=0).astype(np.float32)
        std = np.nanstd(values, axis=0).astype(np.float32)
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError("every value column needs an observed training value")
        std[std < 1e-6] = 1.0
        return cls(mean=mean, std=std)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.mean) / self.std).astype(np.float32)

    def state_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state_dict(cls, state: dict[str, list[float]]) -> Standardizer:
        return cls(
            mean=np.asarray(state["mean"], dtype=np.float32),
            std=np.asarray(state["std"], dtype=np.float32),
        )


def load_csv_values(
    path: str | Path,
    date_column: str | None = "date",
    value_columns: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    frame = pd.read_csv(path)
    if value_columns:
        columns = list(value_columns)
    else:
        columns = [column for column in frame.columns if column != date_column]
        columns = [column for column in columns if pd.api.types.is_numeric_dtype(frame[column])]
    if not columns:
        raise ValueError("CSV contains no numeric value columns")
    values = frame[columns].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("CSV contains NaN or infinite values; clean source data before windowing")
    return values, columns


def observation_time_gaps(observed: np.ndarray) -> np.ndarray:
    """Return normalized steps since the latest observation for each channel."""
    length, channels = observed.shape
    gaps = np.zeros((length, channels), dtype=np.float32)
    running = np.zeros(channels, dtype=np.float32)
    for step in range(length):
        running = (running + 1.0) * (~observed[step])
        gaps[step] = running / max(length, 1)
    return gaps


class WindowDataset(Dataset):
    def __init__(
        self,
        values: np.ndarray,
        starts: Sequence[int],
        context_length: int,
        prediction_length: int,
        missing: dict,
        seed: int,
        epoch_mask_augmentation: bool = False,
        epoch_seed_stride: int = 1_000_003,
    ) -> None:
        self.values = values
        self.starts = list(starts)
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.missing = missing
        self.seed = seed
        self.epoch_mask_augmentation = bool(epoch_mask_augmentation)
        self.epoch_seed_stride = int(epoch_seed_stride)
        self.mask_epoch = 0
        if self.epoch_seed_stride <= 0:
            raise ValueError("epoch_seed_stride must be positive")

    @property
    def effective_mask_seed(self) -> int:
        if not self.epoch_mask_augmentation:
            return self.seed
        return self.seed + self.mask_epoch * self.epoch_seed_stride

    def set_mask_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("mask epoch must be non-negative")
        self.mask_epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = self.starts[index]
        middle = start + self.context_length
        end = middle + self.prediction_length
        context = self.values[start:middle].copy()
        future = self.values[middle:end].copy()
        rng = np.random.default_rng(self.effective_mask_seed + index * 104729)
        observed = make_observation_mask(
            context.shape,
            mode=self.missing["mode"],
            ratio=self.missing["ratio"],
            block_length=self.missing.get("block_length", 5),
            rng=rng,
        )
        future_observed = np.ones_like(future, dtype=bool)
        filled = interpolate_missing(context, observed)
        return {
            "window_start": torch.tensor(start, dtype=torch.int64),
            "context_true": torch.from_numpy(context),
            "context_observed": torch.from_numpy(
                np.where(observed, context, 0.0).astype(np.float32)
            ),
            "context_filled": torch.from_numpy(filled),
            "observed_mask": torch.from_numpy(observed.astype(np.float32)),
            "time_gap": torch.from_numpy(observation_time_gaps(observed)),
            "future": torch.from_numpy(future),
            "future_observed_mask": torch.from_numpy(future_observed.astype(np.float32)),
        }


def make_datasets(config: dict, scaler_state: dict | None = None):
    data_cfg = config["data"]
    path = Path(data_cfg["path"])
    missing_cfg = data_cfg.get("missing", {"mode": "none", "ratio": 0.0})
    values, columns = load_csv_values(
        path,
        date_column=data_cfg.get("date_column", "date"),
        value_columns=data_cfg.get("value_columns"),
    )
    n_rows = len(values)
    train_end = int(n_rows * data_cfg["train_ratio"])
    val_end = train_end + int(n_rows * data_cfg["val_ratio"])
    test_boundary = val_end + int(n_rows * data_cfg["reserved_ratio"])
    if not 0 < train_end < val_end <= test_boundary < n_rows:
        raise ValueError("invalid chronological split")
    if scaler_state is None:
        scaler = Standardizer.fit(values[:train_end])
    else:
        scaler = Standardizer.from_state_dict(scaler_state)
    normalized = scaler.transform(values)

    context = int(data_cfg["context_length"])
    horizon = int(data_cfg["prediction_length"])
    stride = int(data_cfg.get("stride", 1))
    max_start = n_rows - context - horizon
    if max_start < 0:
        raise ValueError("dataset is shorter than context_length + prediction_length")

    train_starts = list(range(0, max(0, train_end - context - horizon + 1), stride))
    val_start = max(0, train_end - context)
    val_stop = max(val_start, val_end - context - horizon + 1)
    test_start = max(0, test_boundary - context)
    test_stop = max(test_start, n_rows - context - horizon + 1)
    val_starts = list(range(val_start, val_stop, stride))
    test_starts = list(range(test_start, test_stop, stride))
    training = config["training"]
    mask_seeds = {
        "train": config["seed"],
        "val": missing_cfg.get("validation_seed", 1002026),
        "test": missing_cfg.get("test_seed", 2002026),
    }
    datasets = {}
    for name, starts in (("train", train_starts), ("val", val_starts), ("test", test_starts)):
        if not starts:
            raise ValueError(f"{name} split contains no complete windows")
        datasets[name] = WindowDataset(
            normalized,
            starts,
            context,
            horizon,
            missing_cfg,
            mask_seeds[name],
            epoch_mask_augmentation=name == "train" and training["train_epoch_mask_augmentation"],
            epoch_seed_stride=training["train_epoch_mask_seed_stride"],
        )
    return datasets, scaler, columns
