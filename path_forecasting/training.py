"""Shared training, validation selection and evaluation of all PATH experiments."""

import time
from pathlib import Path

import numpy as np
import torch

from .data import make_datasets
from .engine import _batch_to_device, _load_backbone, _loader
from .metrics import masked_regression_metrics, per_channel_masked_regression_metrics
from .models import (
    DifferentiableImputer,
    MissingHistoryForecastSystem,
    imputer_kind,
    masked_mse,
    objective,
    predict_batch,
)
from .utils import (
    Progress,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
    save_json,
    seed_everything,
    select_device,
)


def setup(cfg):
    device = select_device(cfg["device"])
    backbone, payload = _load_backbone(cfg, device)
    backbone.eval().requires_grad_(False)
    datasets, scaler, columns = make_datasets(cfg, payload["scaler"])
    return device, backbone, datasets, scaler, columns


def batches(dataset, cfg, device, *, training):
    loader = _loader(dataset, cfg, shuffle=training)
    key = "max_train_batches" if training else "max_val_batches"
    limit = cfg["training"].get(key, 0)
    for index, batch in enumerate(loader):
        if limit and index >= limit:
            break
        yield _batch_to_device(batch, device)


def warmup(cfg, kind):
    """Both architectures receive the same reconstruction pretraining protocol."""
    seed_everything(cfg["training_seed"] + 11)
    device = select_device(cfg["device"])
    payload = load_checkpoint(cfg["backbone_checkpoint"], torch.device("cpu"))
    datasets, _, columns = make_datasets(cfg, payload["scaler"])
    del payload
    model = DifferentiableImputer(
        kind, cfg["data"]["context_length"], len(columns), cfg["imputer_options"][kind]
    ).to(device)
    opts = cfg["forecast_training"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=opts["lr"], weight_decay=cfg["training"]["weight_decay"]
    )
    path = Path(cfg["run_dir"]) / "warmup" / f"{kind}.pt"
    best, stale, logs = float("inf"), 0, []
    started = time.perf_counter()
    for epoch in range(opts["warmup_epochs"]):
        datasets["train"].set_mask_epoch(epoch)
        seed_everything(cfg["training_seed"] + 10000 + epoch)
        model.train()
        progress = Progress(
            cfg,
            f"warmup {kind} epoch {epoch + 1}",
            min(
                len(_loader(datasets["train"], cfg, True)),
                cfg["training"].get("max_train_batches", 0) or 10**12,
            ),
        )
        for index, batch in enumerate(batches(datasets["train"], cfg, device, training=True)):
            prediction = model(batch["context_observed"], batch["observed_mask"])
            loss = masked_mse(prediction, batch["context_true"], 1 - batch["observed_mask"])
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite warmup loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["training"]["grad_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            progress.update(index + 1, f"loss={loss.item():.6f}")
        model.eval()
        squared, count = 0.0, 0.0
        with torch.no_grad():
            for batch in batches(datasets["val"], cfg, device, training=False):
                prediction = model(batch["context_observed"], batch["observed_mask"])
                mask = 1 - batch["observed_mask"]
                squared += float(((prediction - batch["context_true"]).square() * mask).sum())
                count += float(mask.sum())
        if count <= 0:
            raise ValueError("warmup requires missing validation positions")
        score = squared / count
        logs.append({"epoch": epoch + 1, "validation_reconstruction_mse": score})
        if score < best:
            best, stale = score, 0
            save_checkpoint(
                path,
                {
                    "model": model.state_dict(),
                    "epoch": epoch + 1,
                    "validation_mse": score,
                    "kind": kind,
                },
            )
        else:
            stale += 1
        print(f"warmup {kind} epoch={epoch + 1} validation={score:.8f}", flush=True)
        if stale >= opts["patience"]:
            break
    chosen = load_checkpoint(path, device)
    chosen.update(
        training_seconds=time.perf_counter() - started,
        protocol_version=cfg["protocol_version"],
    )
    save_checkpoint(path, chosen)
    save_json(path.with_suffix(".log.json"), logs)


def build_system(cfg, method, columns, device):
    seed_everything(cfg["training_seed"] + 21)
    kind = imputer_kind(method)
    warm = load_checkpoint(Path(cfg["run_dir"]) / "warmup" / f"{kind}.pt", torch.device("cpu"))
    return MissingHistoryForecastSystem(cfg, method, len(columns), warm["model"]).to(device)


@torch.no_grad()
def validation(cfg, system, backbone, dataset, device):
    system.eval()
    squared, count = 0.0, 0.0
    for batch in batches(dataset, cfg, device, training=False):
        prediction, _, _, _ = predict_batch(system, backbone, batch, "val")
        mask = batch["future_observed_mask"]
        squared += float(((prediction - batch["future"]).square() * mask).sum())
        count += float(mask.sum())
    if count <= 0:
        raise ValueError("validation has no future targets")
    return squared / count


def train(cfg, method):
    device, backbone, datasets, _, columns = setup(cfg)
    model = build_system(cfg, method, columns, device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    opts = cfg["forecast_training"]
    optimizer = torch.optim.AdamW(
        parameters, lr=opts["lr"], weight_decay=cfg["training"]["weight_decay"]
    )
    path = Path(cfg["run_dir"]) / method / "model.pt"
    # Epoch zero competes with the trained checkpoints on validation MSE.
    best = validation(cfg, model, backbone, datasets["val"], device)
    if not torch.isfinite(torch.tensor(best)):
        raise FloatingPointError("invalid initial validation")

    def payload(epoch):
        return {
            "model": model.state_dict(),
            "epoch": epoch,
            "validation_mse": best,
            "method": method,
            "protocol_version": cfg["protocol_version"],
        }

    save_checkpoint(path, payload(0))
    stale, logs = 0, []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for epoch in range(opts["epochs"]):
        datasets["train"].set_mask_epoch(epoch)
        seed_everything(cfg["training_seed"] + 20000 + epoch)
        model.train()
        sums, steps = {}, 0
        progress = Progress(
            cfg,
            f"{method} epoch {epoch + 1}",
            min(
                len(_loader(datasets["train"], cfg, True)),
                cfg["training"].get("max_train_batches", 0) or 10**12,
            ),
        )
        for batch in batches(datasets["train"], cfg, device, training=True):
            prediction, mean, dist, correction = predict_batch(
                model, backbone, batch, "train", epoch
            )
            loss, pieces = objective(cfg, prediction, mean, dist, correction, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite {method} loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters, cfg["training"]["grad_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            for key, value in {"loss": loss, **pieces}.items():
                sums[key] = sums.get(key, 0.0) + float(value.detach())
            steps += 1
            progress.update(steps, f"future_mse={pieces['future_mse'].item():.6f}")
        if not steps:
            raise ValueError("no training batches")
        score = validation(cfg, model, backbone, datasets["val"], device)
        logs.append(
            {"epoch": epoch + 1, "validation_mse": score, **{k: v / steps for k, v in sums.items()}}
        )
        save_json(path.with_name("training_log.json"), logs)
        print(f"{method}: {logs[-1]}", flush=True)
        if score < best - 1e-12:
            best, stale = score, 0
            save_checkpoint(path, payload(epoch + 1))
        else:
            stale += 1
        if stale >= opts["patience"]:
            break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    chosen = load_checkpoint(path, device)
    chosen.update(
        training_seconds=time.perf_counter() - started,
        training_peak_cuda_bytes=torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        trainable_parameters=count_parameters(model),
        total_system_parameters=count_parameters(model, False) + count_parameters(backbone, False),
        residual_parameters=count_parameters(model.residual) if model.residual is not None else 0,
    )
    save_checkpoint(path, chosen)


@torch.no_grad()
def evaluate(cfg, method):
    device, backbone, datasets, scaler, columns = setup(cfg)
    model = build_system(cfg, method, columns, device)
    root = Path(cfg["run_dir"]) / method
    chosen = load_checkpoint(root / "model.pt", device)
    if chosen["method"] != method or chosen["protocol_version"] != cfg["protocol_version"]:
        raise ValueError("checkpoint identity mismatch")
    model.load_state_dict(chosen["model"])
    model.eval()
    parts = {}
    seconds = 0.0
    loader = _loader(datasets["test"], cfg, False)
    record_predictions = cfg["save_predictions"]
    progress = Progress(cfg, f"test {method}", len(loader))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for index, batch in enumerate(loader):
        limit = cfg.get("inference", {}).get("max_batches", 0)
        if limit and index >= limit:
            break
        batch = _batch_to_device(batch, device)
        if index == 0:
            predict_batch(model, backbone, batch, "test")  # untimed warm-up
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        prediction, mean, _, _ = predict_batch(model, backbone, batch, "test")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds += time.perf_counter() - started
        values = {
            "candidate": prediction,
            "target": batch["future"],
            "target_mask": batch["future_observed_mask"],
            "history_observed_mask": batch["observed_mask"],
            "imputed": mean,
            "history": batch["context_true"],
        }
        if record_predictions:
            values["reference"] = backbone.forecast(
                batch["context_filled"], cfg["data"]["prediction_length"]
            )
            values["starts"] = batch["window_start"]
        for key, value in values.items():
            parts.setdefault(key, []).append(value.cpu())
        progress.update(index + 1)
    if not parts:
        raise ValueError("no test batches")
    values = {k: torch.cat(v) for k, v in parts.items()}
    pred, target, mask = (values[k] for k in ("candidate", "target", "target_mask"))
    std, mean = torch.tensor(scaler.std), torch.tensor(scaler.mean)
    metrics = {
        "raw_forecast_normalized": masked_regression_metrics(pred, target, mask),
        "raw_forecast": masked_regression_metrics(pred * std + mean, target * std + mean, mask),
        "per_channel_forecast_normalized": dict(
            zip(columns, per_channel_masked_regression_metrics(pred, target, mask))
        ),
        "imputation_normalized": masked_regression_metrics(
            values["imputed"], values["history"], 1 - values["history_observed_mask"]
        ),
    }
    metadata = {
        "method": method,
        "protocol_version": cfg["protocol_version"],
        "training_seed": cfg["training_seed"],
        "checkpoint_epoch": chosen["epoch"],
        "validation_mse": chosen["validation_mse"],
        "selection": "validation_forecast_mse",
        "future_supervision": True,
        "residual_inputs": "observed,mask,gap,linear_history"
        if model.residual is not None
        else None,
        "timed_prediction_seconds": seconds,
        "windows_per_second": len(pred) / seconds,
        "timing_scope": "Warm end-to-end prediction including imputation, adaptation, sampling and forecasting.",
        "test_windows": len(pred),
        "partial": bool(cfg.get("inference", {}).get("max_batches", 0)),
        **{
            k: chosen[k]
            for k in (
                "training_seconds",
                "training_peak_cuda_bytes",
                "trainable_parameters",
                "total_system_parameters",
                "residual_parameters",
            )
        },
    }
    metrics["metadata"] = metadata
    if record_predictions:
        metrics["linear_forecast_normalized"] = masked_regression_metrics(
            values["reference"], target, mask
        )
        np.savez_compressed(
            root / "predictions.npz",
            columns=columns,
            **{
                k: values[k].numpy()
                for k in (
                    "reference",
                    "candidate",
                    "target",
                    "target_mask",
                    "starts",
                    "history_observed_mask",
                )
            },
        )
    save_json(root / "metrics.json", metrics)
    print(method, metrics["raw_forecast_normalized"], flush=True)
