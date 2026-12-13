from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


class Progress:
    """Periodic flushed stage logs, including silent initial validation."""

    def __init__(self, cfg, stage, total):
        self.stage, self.total = stage, total
        self.interval = max(1.0, float(cfg.get("logging", {}).get("progress_seconds", 30)))
        self.started = self.last = time.perf_counter()
        print(f"[{time.strftime('%H:%M:%S')}] {stage}: starting; {total} batches", flush=True)

    def update(self, done, detail=""):
        now = time.perf_counter()
        if done == 1 or done == self.total or now - self.last >= self.interval:
            elapsed = now - self.started
            eta = elapsed / max(done, 1) * max(self.total - done, 0)
            print(
                f"[{time.strftime('%H:%M:%S')}] {self.stage}: {done}/{self.total} "
                f"elapsed={elapsed / 60:.1f}min ETA={eta / 60:.1f}min {detail}",
                flush=True,
            )
            self.last = now


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    return torch.load(Path(path), map_location=device, weights_only=True)


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    temporary.replace(path)


def count_parameters(module: torch.nn.Module, trainable_only: bool = True) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad or not trainable_only
    )
