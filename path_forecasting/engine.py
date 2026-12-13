from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .backbone import SmallTimeMoeBackbone
from .data import make_datasets
from .utils import (
    count_parameters,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
    select_device,
)


def _loader(dataset, config: dict, shuffle: bool) -> DataLoader:
    training = config.get("training", {})
    batch_size = int(training.get("batch_size", 16))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=int(training.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        drop_last=shuffle and len(dataset) >= batch_size,
    )


def _batch_to_device(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _build_backbone(config: dict, device: torch.device) -> SmallTimeMoeBackbone:
    model = SmallTimeMoeBackbone(config["model"])
    return model.to(device)


def train_backbone(config: dict) -> Path:
    seed_everything(int(config.get("seed", 2026)))
    device = select_device(config.get("device", "auto"))
    datasets, scaler, columns = make_datasets(config)
    train_loader = _loader(datasets["train"], config, shuffle=True)
    val_loader = _loader(datasets["val"], config, shuffle=False)
    model = _build_backbone(config, device)
    training = config.get("training", {})
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("backbone_lr", 1e-4)),
        weight_decay=float(training.get("weight_decay", 1e-2)),
    )
    epochs = int(training.get("backbone_epochs", 20))
    best_loss = float("inf")
    checkpoint_path = Path(config["backbone_checkpoint"])
    print(f"Backbone parameters: {count_parameters(model):,}; device: {device}")

    for epoch in range(1, epochs + 1):
        model.train()
        train_total = 0.0
        train_count = 0
        for batch in train_loader:
            if int(training.get("max_train_batches", 0)) > 0 and train_count >= int(
                training["max_train_batches"]
            ):
                break
            batch = _batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.training_loss(
                batch["context_true"],
                batch["future"],
                batch["future_observed_mask"],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(training.get("grad_clip", 1.0))
            )
            optimizer.step()
            train_total += float(loss.item())
            train_count += 1

        model.eval()
        val_total = 0.0
        val_count = 0
        with torch.no_grad():
            for batch in val_loader:
                if int(training.get("max_val_batches", 0)) > 0 and val_count >= int(
                    training["max_val_batches"]
                ):
                    break
                batch = _batch_to_device(batch, device)
                val_total += float(
                    model.training_loss(
                        batch["context_true"],
                        batch["future"],
                        batch["future_observed_mask"],
                    ).item()
                )
                val_count += 1
        train_loss = train_total / max(train_count, 1)
        val_loss = val_total / max(val_count, 1)
        print(f"backbone epoch {epoch:03d}: train={train_loss:.6f} val={val_loss:.6f}")
        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(
                checkpoint_path,
                {
                    "model": model.state_dict(),
                    "model_config": config["model"],
                    "scaler": scaler.state_dict(),
                    "columns": columns,
                    "best_val_loss": best_loss,
                    "epoch": epoch,
                    "training_seed": int(config.get("seed", 2026)),
                    "training_context": "complete_history",
                    "context_length": int(config["data"]["context_length"]),
                    "prediction_length": int(config["data"]["prediction_length"]),
                    "stride": int(config["data"].get("stride", 1)),
                    "protocol_version": config.get("protocol_version"),
                    "data_config": config["data"],
                },
            )
    return checkpoint_path


def _validate_backbone_protocol(config, checkpoint):
    stored = checkpoint.get("data_config")
    if stored is None:
        raise ValueError("fair comparison requires a backbone with recorded data boundaries")
    fields = (
        "path",
        "date_column",
        "value_columns",
        "context_length",
        "prediction_length",
        "stride",
        "train_ratio",
        "val_ratio",
        "reserved_ratio",
    )
    for field in fields:
        if stored.get(field) != config["data"].get(field):
            raise ValueError(f"backbone data protocol mismatch: {field}")
    if checkpoint.get("training_seed") != int(
        config.get("training_seed", config.get("seed", 2026))
    ):
        raise ValueError("backbone training seed mismatch")
    if checkpoint.get("protocol_version") != config.get("protocol_version"):
        raise ValueError("backbone protocol version mismatch")


def _load_backbone(config: dict, device: torch.device):
    path = Path(config["backbone_checkpoint"])
    checkpoint = load_checkpoint(path, device)
    _validate_backbone_protocol(config, checkpoint)
    model = _build_backbone(config, device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint
