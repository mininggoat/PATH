"""Validate the archived paper records and reproduce the headline comparisons."""

import csv
import math
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results"
DATASETS = ("etth1", "etth2", "ettm1", "ettm2")
SEEDS = (2025, 2026, 2027)
MAIN = ("saits", "units", "path")
METHODS = {
    "six": MAIN + tuple(f"{name}_no_residual" for name in MAIN),
    "deterministic": ("deterministic", "path"),
}


def read_records(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["suite"], row["dataset"], int(row["seed"]), row["method"])
            yield key, row


def validate():
    expected = {
        (suite, dataset, seed, method)
        for suite, methods in METHODS.items()
        for method in methods
        for dataset in DATASETS
        for seed in SEEDS
    }
    runs = {}
    for key, row in read_records("all_runs.csv"):
        if key not in expected or key in runs or row["partial"] != "False":
            raise ValueError(f"Unexpected, duplicate or partial run {key}")
        for metric in (
            "mse", "mae", "validation_mse", "imputation_mse", "imputation_mae",
            "training_seconds", "windows_per_second",
        ):
            value = float(row[metric])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {metric} in {key}")
        runs[key] = row
    if expected != runs.keys():
        raise ValueError(f"Missing runs {expected - runs.keys()}")

    curves = {key: {} for key in runs}
    for key, row in read_records("training_curves.csv"):
        epoch = int(row["epoch"])
        value = float(row["validation_mse"])
        losses = ("loss", "future_mse", "reconstruction_mse", "nll", "correction_penalty")
        if (
            key not in curves or epoch in curves[key] or value < 0 or not math.isfinite(value)
            or not all(math.isfinite(float(row[name])) for name in losses)
        ):
            raise ValueError(f"Invalid validation record for {key} at epoch {epoch}")
        curves[key][epoch] = value
    for key, curve in curves.items():
        epoch = int(runs[key]["selected_epoch"])
        best = float(runs[key]["validation_mse"])
        if not curve or sorted(curve) != list(range(1, len(curve) + 1)):
            raise ValueError(f"Incomplete curve for {key}")
        # The archive logs training from epoch 1. Epoch 0 is eligible for selection.
        if (epoch != 0 and curve.get(epoch) != best) or min(curve.values()) < best - 1e-12:
            raise ValueError(f"Checkpoint and validation curve disagree for {key}")
    epochs = sum(map(len, curves.values()))
    if epochs != 854:
        raise ValueError(f"Expected 854 recorded adaptation epochs, found {epochs}")
    print(f"Verified {len(runs)} runs and {epochs} epoch records.")
    return runs


def main():
    runs = validate()
    pairs = [(dataset, seed) for dataset in DATASETS for seed in SEEDS]
    wins = set(pairs)
    residual_wins = set(pairs)
    for metric in ("mse", "mae"):

        def score(suite, dataset, seed, method):
            return float(runs[suite, dataset, seed, method][metric])

        leaders = sum(
            score("six", dataset, seed, "path")
            < min(score("six", dataset, seed, name) for name in ("saits", "units"))
            for dataset, seed in pairs
        )
        print(
            f"Lowest {metric.upper()} with the residual head: PATH in {leaders}/{len(pairs)} pairs."
        )
        residual_wins.intersection_update(
            (dataset, seed)
            for dataset, seed in pairs
            if score("six", dataset, seed, "path") < score("six", dataset, seed, "path_no_residual")
        )
        gains = []
        for dataset in DATASETS:
            averages = [
                mean(score("six", dataset, seed, method) for seed in SEEDS) for method in MAIN
            ]
            print(f"  {dataset}  SAITS {averages[0]:.6f}  UniTS {averages[1]:.6f}  PATH {averages[2]:.6f}")
            scores = {}
            for method in METHODS["deterministic"]:
                scores[method] = mean(
                    score("deterministic", dataset, seed, method) for seed in SEEDS
                )
            gain = 100 * (1 - scores["path"] / scores["deterministic"])
            gains.append(gain)
            print(
                f"  {dataset}  deterministic {scores['deterministic']:.6f}  PATH {scores['path']:.6f}  reduction {gain:.3f}%"
            )
        print(f"Equal-weight {metric.upper()} reduction across datasets: {mean(gains):.2f}%")
        wins.intersection_update(
            (dataset, seed)
            for dataset, seed in pairs
            if score("deterministic", dataset, seed, "path")
            < score("deterministic", dataset, seed, "deterministic")
        )
    print(
        f"PATH improved both errors over the deterministic adapter in {len(wins)}/{len(pairs)} pairs."
    )
    print(f"The residual head reduced both PATH errors in {len(residual_wins)}/{len(pairs)} pairs.")
    for method in METHODS["deterministic"]:
        records = [runs["deterministic", d, s, method] for d, s in pairs]
        hours = sum(float(r["training_seconds"]) for r in records) / 3600
        throughput = mean(float(r["windows_per_second"]) for r in records)
        print(f"{method}: {hours:.2f} adaptation hours, {throughput:.0f} windows/s")


if __name__ == "__main__":
    main()
