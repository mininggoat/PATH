"""Run the PATH paper experiments from a source checkout."""

import argparse
import copy
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock, Timeout

from path_forecasting.engine import train_backbone
from path_forecasting.models import SUITES, imputer_kind
from path_forecasting.training import evaluate, train, warmup
from path_forecasting.utils import save_json

ROOT = Path(__file__).resolve().parent
DATASETS = json.loads((ROOT / "configs/datasets.json").read_text(encoding="utf-8"))
CURVE_METRICS = (
    "validation_mse", "loss", "future_mse", "reconstruction_mse", "nll", "correction_penalty"
)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def record_config(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(
                f"Run settings or sources differ at {path}. Choose a new --output-root."
            )
    else:
        save_json(path, value)


def configure_smoke(cfg, root):
    """Use small models and a deterministic two-channel synthetic series."""
    data = root / "synthetic.csv"
    with data.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["date", "a", "b"])
        for i in range(400):
            writer.writerow([i, float(np.sin(i / 8)), float(np.cos(i / 11))])
    cfg["data"].update(context_length=32, prediction_length=8, stride=8)
    cfg["model"].update(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_experts=2,
        num_experts_per_tok=1,
        horizon_lengths=[1, 4, 8],
    )
    cfg["channel_local_imputer"].update(d_model=16, num_layers=1, num_heads=2, feedforward=32)
    cfg["imputer_options"]["saits"].update(
        n_layers=1, d_model=16, n_heads=2, d_k=8, d_v=8, d_ffn=32
    )
    cfg["imputer_options"]["units"].update(d_model=16, n_heads=2, e_layers=1, patch_len=8, stride=8)
    cfg["training"].update(batch_size=2, backbone_epochs=1, max_train_batches=2, max_val_batches=1)
    cfg["forecast_training"].update(epochs=1, warmup_epochs=1, residual_width=8)
    cfg["inference"] = {"max_batches": 1}
    cfg["probabilistic_history"].update(train_samples=2, eval_samples=2, forecast_batch_size=4)
    return data


def prepare(args, root):
    methods = list(SUITES[args.suite])
    files = [ROOT / "run.py", *sorted((ROOT / "path_forecasting").rglob("*.py"))]
    manifest = {
        "suite": args.suite,
        "datasets": args.datasets,
        "seeds": args.seeds,
        "methods": methods,
        "smoke": args.smoke,
        "sources": {p.relative_to(ROOT).as_posix(): digest(p) for p in files},
    }
    template = read_json(ROOT / "configs/ett.json")
    template.update(
        methods=methods,
        device=args.device,
        save_predictions=args.save_predictions,
        protocol_version=f"path_{args.suite}_v1" + ("_smoke" if args.smoke else ""),
    )
    manifest_path = root / "experiment_manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError(f"Different experiment in {root}. Choose a new --output-root.")
    configs = []
    for dataset in args.datasets:
        if args.smoke:
            data = configure_smoke(template, root)
        else:
            info = DATASETS[dataset]
            data = args.data_dir.resolve() / info["file"]
            if not data.is_file():
                raise FileNotFoundError(f"Missing {data}. See README.md for ETT-small setup.")
        data_hash = digest(data)
        if not args.smoke and data_hash != info["sha256"]:
            raise ValueError(
                f"{data} differs from the paper data. Check the file and line endings."
            )
        for seed in args.seeds:
            run_dir = root / f"{dataset}_seed{seed}"
            cfg = copy.deepcopy(template)
            cfg.update(
                seed=seed,
                training_seed=seed,
                dataset=dataset,
                data_sha256=data_hash,
                run_dir=str(run_dir),
                backbone_checkpoint=str(run_dir / "backbone/backbone.pt"),
            )
            cfg["data"]["path"] = str(data)
            configs.append(cfg)
    record_config(manifest_path, manifest)
    for cfg in configs:
        record_config(Path(cfg["run_dir"]) / "config.json", cfg)
    return configs


def stages(cfg):
    run = Path(cfg["run_dir"])
    backbone = Path(cfg["backbone_checkpoint"])
    yield "backbone", None, [backbone], []
    for kind in dict.fromkeys(imputer_kind(method) for method in cfg["methods"]):
        yield (
            "warmup",
            kind,
            [run / "warmup" / f"{kind}.pt", run / "warmup" / f"{kind}.log.json"],
            [backbone],
        )
    for stage in ("train", "evaluate"):
        for method in cfg["methods"]:
            folder = run / method
            dependencies = [backbone, run / "warmup" / f"{imputer_kind(method)}.pt"]
            if stage == "train":
                outputs = [folder / "model.pt", folder / "training_log.json"]
            else:
                dependencies.append(folder / "model.pt")
                outputs = [folder / "metrics.json"]
                if cfg["save_predictions"]:
                    outputs.append(folder / "predictions.npz")
            yield stage, method, outputs, dependencies


def run_group(cfg):
    folder = Path(cfg["run_dir"])
    for stage, method, outputs, dependencies in stages(cfg):
        marker = outputs[0].with_suffix(".done.json")
        inputs = [folder / "config.json", *dependencies]
        hashes = {p.relative_to(folder).as_posix(): digest(p) for p in inputs}
        label = f"{folder.name} {stage} {method or ''}"
        if marker.exists():
            recorded = read_json(marker)
            if recorded["inputs"] == hashes and all(
                p.is_file() and recorded["outputs"].get(p.name) == digest(p) for p in outputs
            ):
                print(f"Verified {label}", flush=True)
                continue
            marker.unlink()
        print(f"Running {label}", flush=True)
        if stage == "backbone":
            complete = copy.deepcopy(cfg)
            complete["data"]["missing"] = {"mode": "none", "ratio": 0.0}
            train_backbone(complete)
        else:
            {"warmup": warmup, "train": train, "evaluate": evaluate}[stage](cfg, method)
        save_json(marker, {"inputs": hashes, "outputs": {p.name: digest(p) for p in outputs}})


def write_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def checked_record(folder, stage, filename):
    """Check stage inputs and the requested artifact before reading its JSON."""
    marker = folder / f"{stage}.done.json"
    path = folder / filename
    if not marker.is_file() or not path.is_file():
        raise ValueError(f"Incomplete run at {folder}. Resume with the run command.")
    record = read_json(marker)
    for key, expected in record["inputs"].items():
        source = folder.parent / key
        if not source.is_file() or digest(source) != expected:
            raise ValueError(f"Changed or missing {source}. Resume with the run command.")
    if digest(path) != record["outputs"].get(filename):
        raise ValueError(f"Invalid checksum at {path}. Resume with the run command.")
    return read_json(path)


def training_curve(folder, identity, meta):
    # The adaptation log starts at one. Epoch zero is recorded only in all_runs.
    log = checked_record(folder, "model", "training_log.json")
    rows = []
    for epoch, entry in enumerate(log, 1):
        values = {key: entry[key] for key in CURVE_METRICS}
        if entry["epoch"] != epoch or not all(map(math.isfinite, values.values())):
            raise ValueError(f"Invalid training record at {folder}, epoch {epoch}")
        rows.append({**identity, "epoch": epoch, **values})
    selected = meta["checkpoint_epoch"]
    best = meta["validation_mse"]
    if (
        not rows or not 0 <= selected <= len(rows) or not math.isfinite(best)
        or (selected and rows[selected - 1]["validation_mse"] != best)
        or min(row["validation_mse"] for row in rows) < best - 1e-12
    ):
        raise ValueError(f"Training curve and selected checkpoint disagree at {folder}")
    return rows


def aggregate(root):
    manifest = read_json(root / "experiment_manifest.json")
    rows, summary, curves = [], [], []
    for dataset in manifest["datasets"]:
        for method in manifest["methods"]:
            group = []
            for seed in manifest["seeds"]:
                folder = root / f"{dataset}_seed{seed}" / method
                result = checked_record(folder, "metrics", "metrics.json")
                meta = result["metadata"]
                if meta["method"] != method or meta["training_seed"] != seed:
                    raise ValueError(f"Invalid metrics identity at {folder}")
                identity = dict(suite=manifest["suite"], dataset=dataset, seed=seed, method=method)
                curves.extend(training_curve(folder, identity, meta))
                metrics = result["raw_forecast_normalized"]
                history = result["imputation_normalized"]
                group.append(
                    dict(
                        **identity,
                        mse=metrics["mse"],
                        mae=metrics["mae"],
                        selected_epoch=meta["checkpoint_epoch"],
                        validation_mse=meta["validation_mse"],
                        imputation_mse=history["mse"],
                        imputation_mae=history["mae"],
                        **{
                            k: meta[k]
                            for k in (
                                "trainable_parameters",
                                "total_system_parameters",
                                "residual_parameters",
                                "training_seconds",
                                "windows_per_second",
                                "training_peak_cuda_bytes",
                                "test_windows",
                                "partial",
                            )
                        },
                    )
                )
            rows.extend(group)
            stats = {"dataset": dataset, "method": method, "n": len(group)}
            for key in ("mse", "mae"):
                values = [row[key] for row in group]
                stats[key + "_mean"] = statistics.mean(values)
                stats[key + "_std"] = statistics.stdev(values) if len(values) > 1 else None
            summary.append(stats)
    write_csv(root / "all_runs.csv", rows)
    write_csv(root / "main_comparison.csv", summary)
    write_csv(root / "training_curves.csv", curves)
    print(f"Summarized {len(rows)} runs and {len(curves)} epochs in {root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("run", "prepare", "aggregate"), nargs="?", default="run"
    )
    parser.add_argument("--suite", choices=SUITES, default="six")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "dataset/ETT-small")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", help="cpu, cuda:0, or another PyTorch device")
    parser.add_argument("--smoke", action="store_true", help="Run one tiny synthetic group")
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Export per-window arrays and linear forecasts",
    )
    args = parser.parse_args()
    if args.smoke and (args.datasets or (args.seeds and len(args.seeds) != 1)):
        parser.error("--smoke uses synthetic data and a single seed")
    args.datasets = ["synthetic"] if args.smoke else args.datasets or list(DATASETS)
    args.seeds = args.seeds or ([2025] if args.smoke else [2025, 2026, 2027])
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.datasets)) != len(args.datasets):
        parser.error("Use distinct seeds and datasets")
    args.device = args.device or ("cpu" if args.smoke else "cuda:0")
    if args.command == "run" and args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or install a CUDA build of PyTorch.")
    if args.device == "cpu":
        torch.set_num_threads(2)
    name = args.suite + ("_smoke" if args.smoke else "")
    root = (args.output_root or ROOT / "outputs" / name).resolve()
    if root == ROOT or root.is_relative_to(ROOT / "results"):
        parser.error("Choose a separate run directory outside the archived results")
    if args.command == "aggregate" and not (root / "experiment_manifest.json").is_file():
        parser.error(f"No run manifest in {root}. Set --output-root to a completed run directory.")
    root.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(root / ".run.lock", timeout=0):
            if args.command != "aggregate":
                configs = prepare(args, root)
                print(f"Prepared {len(configs)} groups x {len(SUITES[args.suite])} methods")
                if args.command == "prepare":
                    return
                for cfg in configs:
                    run_group(cfg)
            aggregate(root)
    except Timeout:
        parser.error(f"Another process is using {root}")


if __name__ == "__main__":
    main()
