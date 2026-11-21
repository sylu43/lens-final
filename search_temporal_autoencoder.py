"""Search temporal autoencoder hyperparameters using validation F1 only."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import torch

from train_autoencoder import (
    TemporalAutoencoder, load_split, positive_int, reconstruction_errors, temporal_histories,
)


FIELDS = [
    "trial", "epochs", "learning_rate", "batch_size", "latent_dim", "patience",
    "best_epoch", "best_validation_adl_mse", "validation_f1", "validation_precision",
    "validation_recall", "validation_specificity", "validation_accuracy", "threshold", "trial_dir",
]
CONFIG_FIELDS = ("epochs", "learning_rate", "batch_size", "latent_dim", "patience")


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def configurations(
    ranges: dict[str, tuple[float, float]],
    count: int | None,
    seed: int,
    excluded: set[tuple[int, float, int, int, int]] | None = None,
):
    """Yield unique random configurations; unbounded when count is None."""
    rng = random.Random(seed)
    seen = set(excluded or ())
    log_low, log_high = (math.log(value) for value in ranges["learning_rate"])
    produced = 0
    attempts = 0
    while count is None or produced < count:
        attempts += 1
        if attempts > 100_000 + 1_000 * produced:
            raise ValueError("could not find enough untried configurations; widen the ranges")
        key = (
            rng.randint(*ranges["epochs"]),
            float(f"{math.exp(rng.uniform(log_low, log_high)):.3g}"),
            rng.randint(*ranges["batch_size"]),
            rng.randint(*ranges["latent_dim"]),
            rng.randint(*ranges["patience"]),
        )
        if key in seen:
            continue
        seen.add(key)
        produced += 1
        yield dict(zip(CONFIG_FIELDS, key))


def rank(result: dict) -> tuple[float, float]:
    return result["validation_f1"], -result["best_validation_adl_mse"]


def data_fingerprint(data_dir: Path) -> str:
    digest = hashlib.sha256()
    for name in (
        "preprocessing_config.json",
        "train_features.npy", "train_labels.npy", "train_metadata.csv",
        "val_features.npy", "val_labels.npy", "val_metadata.csv",
    ):
        digest.update(name.encode())
        with (data_dir / name).open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def verify_legacy_validation(data_dir: Path, output_dir: Path, best: dict, history_length: int) -> None:
    """Check that the legacy best checkpoint reproduces its saved validation scores."""
    trial_dir = output_dir / best["trial_dir"]
    checkpoint = torch.load(trial_dir / "autoencoder.pt", map_location="cpu", weights_only=True)
    if (
        checkpoint["model_type"] != "temporal"
        or checkpoint.get("history_policy") != "repeat"
        or checkpoint["history_length"] != history_length
        or checkpoint["threshold"] != best["threshold"]
    ):
        raise ValueError("existing best checkpoint is incompatible with this search")
    with (data_dir / "preprocessing_config.json").open(encoding="utf-8") as file:
        stride = json.load(file)["stride"]
    if stride != checkpoint["stride"]:
        raise ValueError("existing best checkpoint uses a different preprocessing stride")
    features, labels, metadata = load_split(data_dir, "val")
    histories, labels, metadata = temporal_histories(features, labels, metadata, history_length, stride, "repeat")
    model = TemporalAutoencoder(checkpoint["feature_dim"], checkpoint["latent_dim"])
    model.load_state_dict(checkpoint["model_state_dict"])
    scores = reconstruction_errors(model, histories)
    with (trial_dir / "val_scores.csv").open(newline="", encoding="utf-8") as file:
        saved = list(csv.DictReader(file))
    if len(saved) != len(metadata) or any(
        row["sequence_id"] != meta["sequence_id"]
        or row["window_index"] != meta["window_index"]
        or int(row["any_event_label"]) != int(label)
        or not math.isclose(float(row["reconstruction_error"]), float(score), rel_tol=1e-5, abs_tol=1e-7)
        for row, meta, label, score in zip(saved, metadata, labels, scores)
    ):
        raise ValueError("existing best validation scores do not match the current data")
    print("Legacy search verified against current validation scores; original training data cannot be verified.", flush=True)


def load_existing(output_dir: Path, data_dir: Path, history_length: int, seed: int, fingerprint: str):
    results_path = output_dir / "results.csv"
    summary_path = output_dir / "summary.json"
    if not results_path.exists() and not summary_path.exists():
        return [], None, None
    if results_path.exists() and not summary_path.exists():
        with results_path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames == FIELDS and not list(reader):
                return [], None, None
    if not results_path.exists() or not summary_path.exists():
        raise ValueError("existing search must contain both results.csv and summary.json")
    with results_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != FIELDS:
            raise ValueError("existing results.csv has an incompatible format")
        rows = list(reader)
    with summary_path.open(encoding="utf-8") as file:
        summary = json.load(file)
    if not rows:
        raise ValueError("existing search contains no completed trials")
    if summary["history_length"] != history_length or summary.get("history_policy") != "repeat" or summary["seed"] != seed:
        raise ValueError("existing search uses a different history length, history policy, or seed")
    stored_fingerprint = summary.get("data_fingerprint")
    if stored_fingerprint is not None and stored_fingerprint != fingerprint:
        raise ValueError("existing search uses different training or validation data")
    ids = set()
    for row in rows:
        trial = int(row["trial"])
        if trial < 1 or trial in ids or row["trial_dir"] != f"trial_{trial:03d}":
            raise ValueError("existing results contain invalid or duplicate trial IDs")
        ids.add(trial)
        for field in ("trial", "epochs", "batch_size", "latent_dim", "patience", "best_epoch"):
            row[field] = int(row[field])
        for field in ("learning_rate", "best_validation_adl_mse", "validation_f1", "threshold"):
            row[field] = float(row[field])
        for field in ("validation_precision", "validation_recall", "validation_specificity", "validation_accuracy"):
            row[field] = float(row[field]) if row[field] else None
        if not math.isfinite(row["validation_f1"]) or not math.isfinite(row["best_validation_adl_mse"]):
            raise ValueError("existing results contain invalid ranking metrics")
        if not (output_dir / row["trial_dir"] / "autoencoder.pt").is_file():
            raise ValueError(f"existing trial {trial} is missing its checkpoint")
    best = max(rows, key=rank)
    if stored_fingerprint is None:
        verify_legacy_validation(data_dir, output_dir, best, history_length)
    return rows, best, summary["validation_coverage"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("Autoencoder_Training_Data"))
    parser.add_argument("--output-dir", type=Path, default=Path("temporal_search_full"))
    parser.add_argument(
        "--trials", type=positive_int, default=None,
        help="number of new trials; omit to run until interrupted (Ctrl-C), then resume later",
    )
    parser.add_argument("--history-length", type=positive_int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs-range", type=positive_int, nargs=2, metavar=("MIN", "MAX"), default=[50, 300])
    parser.add_argument("--learning-rate-range", type=positive_float, nargs=2, metavar=("MIN", "MAX"), default=[1e-4, 1e-2])
    parser.add_argument("--batch-size-range", type=positive_int, nargs=2, metavar=("MIN", "MAX"), default=[8, 128])
    parser.add_argument("--latent-dim-range", type=positive_int, nargs=2, metavar=("MIN", "MAX"), default=[8, 128])
    parser.add_argument("--patience-range", type=positive_int, nargs=2, metavar=("MIN", "MAX"), default=[5, 40])
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    for name in ("epochs", "learning_rate", "batch_size", "latent_dim", "patience"):
        low, high = getattr(args, f"{name}_range")
        if low > high:
            parser.error(f"--{name.replace('_', '-')}-range MIN must not exceed MAX")
    if args.history_length < 2:
        parser.error("--history-length must be at least 2")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = args.output_dir / ".search.lock"
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        parser.error(f"search lock exists: {lock_path}; ensure no search is running before removing it")
    try:
        with os.fdopen(lock_fd, "w") as lock:
            lock.write(f"{os.getpid()}\n")
        run_search(args)
    except KeyboardInterrupt:
        print("Interrupted; completed trials are saved. Rerun to continue.", flush=True)
    finally:
        lock_path.unlink()


def run_search(args: argparse.Namespace) -> None:
    fingerprint = data_fingerprint(args.data_dir)
    rows, best, expected_coverage = load_existing(
        args.output_dir, args.data_dir, args.history_length, args.seed, fingerprint
    )
    excluded = {tuple(row[field] for field in CONFIG_FIELDS) for row in rows}
    ranges = {
        name: tuple(getattr(args, f"{name}_range"))
        for name in ("epochs", "learning_rate", "batch_size", "latent_dim", "patience")
    }
    configs = configurations(ranges, args.trials, args.seed, excluded)
    completed = len(rows)
    requested = completed + args.trials if args.trials else None
    existing_ids = [
        int(path.name[6:]) for path in args.output_dir.iterdir()
        if path.name.startswith("trial_") and path.name[6:].isdigit()
    ]
    next_id = max(existing_ids + [row["trial"] for row in rows], default=0) + 1
    trainer = Path(__file__).resolve().with_name("train_autoencoder.py")
    results_path = args.output_dir / "results.csv"
    write_header = not results_path.exists() or results_path.stat().st_size == 0
    with results_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        file.flush()
        for offset, config in enumerate(configs):
            trial = next_id + offset
            trial_dir = args.output_dir / f"trial_{trial:03d}"
            trial_dir.mkdir()
            command = [
                sys.executable, str(trainer),
                "--data-dir", str(args.data_dir),
                "--output-dir", str(trial_dir),
                "--model", "temporal",
                "--threshold-method", "f1",
                "--history-length", str(args.history_length),
                "--history-policy", "repeat",
                "--seed", str(args.seed),
                "--epochs", str(config["epochs"]),
                "--learning-rate", str(config["learning_rate"]),
                "--batch-size", str(config["batch_size"]),
                "--latent-dim", str(config["latent_dim"]),
                "--patience", str(config["patience"]),
            ]
            log_path = trial_dir / "training.log"
            print(f"Trial {trial} ({offset + 1} new): {config}", flush=True)
            with log_path.open("w", encoding="utf-8") as log:
                process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
            if process.returncode != 0:
                raise RuntimeError(f"trial {trial} failed with exit code {process.returncode}; see {log_path}")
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
            completed += 1
            summary = {
                "trials_completed": completed,
                "trials_requested": requested,
                "history_length": args.history_length,
                "history_policy": "repeat",
                "seed": args.seed,
                "data_fingerprint": fingerprint,
                "validation_coverage": coverage,
                "best": best,
            }
            temporary = args.output_dir / "summary.json.tmp"
            with temporary.open("w", encoding="utf-8") as summary_file:
                json.dump(summary, summary_file, indent=2, allow_nan=False)
                summary_file.write("\n")
            temporary.replace(args.output_dir / "summary.json")
            print(f"  validation F1={f1:.4f}; best={best['validation_f1']:.4f} (trial {best['trial']})", flush=True)
    if best is not None:
        print(f"Search complete. Best checkpoint: {args.output_dir / best['trial_dir'] / 'autoencoder.pt'}")


if __name__ == "__main__":
    main()
