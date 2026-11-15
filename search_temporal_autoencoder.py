"""Search temporal autoencoder hyperparameters using validation F1 only."""

import argparse
import csv
import itertools
import json
import math
import random
import subprocess
import sys
from pathlib import Path

from train_autoencoder import positive_int


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def configurations(
    epochs: list[int],
    rates: list[float],
    batches: list[int],
    latents: list[int],
    patiences: list[int],
    count: int,
    seed: int,
) -> list[dict]:
    grid = list(itertools.product(
        sorted(set(epochs)), sorted(set(rates)), sorted(set(batches)),
        sorted(set(latents)), sorted(set(patiences)),
    ))
    if count > len(grid):
        raise ValueError(f"requested {count} trials, but the grid has only {len(grid)} unique configurations")
    return [
        {"epochs": epoch, "learning_rate": rate, "batch_size": batch, "latent_dim": latent, "patience": patience}
        for epoch, rate, batch, latent, patience in random.Random(seed).sample(grid, count)
    ]


def rank(result: dict) -> tuple[float, float]:
    return result["validation_f1"], -result["best_validation_adl_mse"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("Autoencoder_Training_Data"))
    parser.add_argument("--output-dir", type=Path, default=Path("temporal_search"))
    parser.add_argument("--trials", type=positive_int, default=50)
    parser.add_argument("--history-length", type=positive_int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=positive_int, nargs="+", default=[60, 120, 200])
    parser.add_argument("--learning-rates", type=positive_float, nargs="+", default=[0.0003, 0.001, 0.003, 0.01])
    parser.add_argument("--batch-sizes", type=positive_int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--latent-dims", type=positive_int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--patiences", type=positive_int, nargs="+", default=[10, 20, 30])
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.history_length < 2:
        parser.error("--history-length must be at least 2")
    try:
        configs = configurations(
            args.epochs, args.learning_rates, args.batch_sizes, args.latent_dims,
            args.patiences, args.trials, args.seed,
        )
    except ValueError as error:
        parser.error(str(error))

    args.output_dir.mkdir(parents=True, exist_ok=False)
    fields = [
        "trial", "epochs", "learning_rate", "batch_size", "latent_dim", "patience",
        "best_epoch", "best_validation_adl_mse", "validation_f1", "validation_precision",
        "validation_recall", "validation_specificity", "validation_accuracy", "threshold", "trial_dir",
    ]
    best = None
    expected_coverage = None
    trainer = Path(__file__).resolve().with_name("train_autoencoder.py")
    with (args.output_dir / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        file.flush()
        for trial, config in enumerate(configs, 1):
            trial_dir = args.output_dir / f"trial_{trial:03d}"
            trial_dir.mkdir()
            command = [
                sys.executable, str(trainer),
                "--data-dir", str(args.data_dir),
                "--output-dir", str(trial_dir),
                "--model", "temporal",
                "--threshold-method", "f1",
                "--history-length", str(args.history_length),
                "--seed", str(args.seed),
                "--epochs", str(config["epochs"]),
                "--learning-rate", str(config["learning_rate"]),
                "--batch-size", str(config["batch_size"]),
                "--latent-dim", str(config["latent_dim"]),
                "--patience", str(config["patience"]),
            ]
            log_path = trial_dir / "training.log"
            print(f"Trial {trial}/{args.trials}: {config}", flush=True)
            with log_path.open("w", encoding="utf-8") as log:
                completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
            if completed.returncode != 0:
                raise RuntimeError(f"trial {trial} failed with exit code {completed.returncode}; see {log_path}")
            with (trial_dir / "metrics.json").open(encoding="utf-8") as metrics_file:
                metrics = json.load(metrics_file)
            if "test" in metrics or metrics["model_type"] != "temporal" or metrics["threshold_method"] != "f1":
                raise ValueError(f"trial {trial} returned unexpected metrics")
            coverage = metrics["temporal_coverage"]["val"]
            if expected_coverage is None:
                expected_coverage = coverage
            elif coverage != expected_coverage:
                raise ValueError(f"validation coverage changed in trial {trial}")
            validation = metrics["validation"]
            f1 = validation["f1"]
            adl_mse = metrics["best_validation_adl_mse"]
            if f1 is None or not math.isfinite(f1) or not math.isfinite(adl_mse):
                raise ValueError(f"trial {trial} has invalid validation metrics")
            result = {
                "trial": trial,
                **config,
                "best_epoch": metrics["best_epoch"],
                "best_validation_adl_mse": adl_mse,
                "validation_f1": f1,
                "validation_precision": validation["precision"],
                "validation_recall": validation["recall"],
                "validation_specificity": validation["specificity"],
                "validation_accuracy": (
                    (validation["true_positive"] + validation["true_negative"]) / validation["windows"]
                ),
                "threshold": validation["threshold"],
                "trial_dir": trial_dir.name,
            }
            if best is None or rank(result) > rank(best):
                best = result
            writer.writerow(result)
            file.flush()
            summary = {
                "trials_completed": trial,
                "trials_requested": args.trials,
                "history_length": args.history_length,
                "seed": args.seed,
                "validation_coverage": coverage,
                "best": best,
            }
            temporary = args.output_dir / "summary.json.tmp"
            with temporary.open("w", encoding="utf-8") as summary_file:
                json.dump(summary, summary_file, indent=2, allow_nan=False)
                summary_file.write("\n")
            temporary.replace(args.output_dir / "summary.json")
            print(f"  validation F1={f1:.4f}; best={best['validation_f1']:.4f} (trial {best['trial']})", flush=True)
    print(f"Search complete. Best checkpoint: {args.output_dir / best['trial_dir'] / 'autoencoder.pt'}")


if __name__ == "__main__":
    main()
