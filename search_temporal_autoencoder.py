"""Search temporal autoencoder hyperparameters using video-level validation metrics."""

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

from train_autoencoder import positive_int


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


def selection_score_percent(result: dict) -> float:
    return 100 * ((result["validation_accuracy"] - 0.9) + (result["validation_f1"] - 0.87)) / 2


def rank(result: dict) -> tuple[float, float]:
    return selection_score_percent(result), -result["best_validation_adl_mse"]


def write_summary(output_dir: Path, summary: dict) -> None:
    temporary = output_dir / "summary.json.tmp"
    with temporary.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2, allow_nan=False)
        summary_file.write("\n")
    temporary.replace(output_dir / "summary.json")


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


def load_existing(
    output_dir: Path,
    history_length: int,
    seed: int,
    fingerprint: str,
    persistence_windows: int,
    tail_windows: int,
):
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
    if summary.get("evaluation_unit") != "video":
        raise ValueError("existing search uses incompatible evaluation; use a new output directory for video-level results")
    expected_aggregation = "max" if persistence_windows == 1 and not tail_windows else "sustained_max"
    if (
        summary.get("video_score_aggregation") != expected_aggregation
        or summary.get("persistence_windows", 1) != persistence_windows
        or summary.get("tail_windows", 0) != tail_windows
    ):
        raise ValueError("existing search uses different video scoring; use a new output directory")
    if summary["history_length"] != history_length or summary.get("history_policy") != "repeat" or summary["seed"] != seed:
        raise ValueError("existing search uses a different history length, history policy, or seed")
    stored_fingerprint = summary.get("data_fingerprint")
    if stored_fingerprint != fingerprint:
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
        if row["validation_accuracy"] is None or not math.isfinite(row["validation_accuracy"]):
            raise ValueError("existing results contain invalid validation accuracy")
        if not (output_dir / row["trial_dir"] / "autoencoder.pt").is_file():
            raise ValueError(f"existing trial {trial} is missing its checkpoint")
    best = max(rows, key=rank)
    return rows, best, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("Autoencoder_Training_Data"))
    parser.add_argument("--output-dir", type=Path, default=Path("temporal_search_video"))
    parser.add_argument(
        "--trials", type=positive_int, default=None,
        help="number of new trials; omit to run until interrupted (Ctrl-C), then resume later",
    )
    parser.add_argument("--history-length", type=positive_int, default=6)
    parser.add_argument("--persistence-windows", type=positive_int, default=1)
    parser.add_argument("--tail-windows", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rerank-only", action="store_true", help="re-rank completed trials without training")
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
    if args.tail_windows < 0:
        parser.error("--tail-windows must be non-negative")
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
    rows, best, existing_summary = load_existing(
        args.output_dir,
        args.history_length,
        args.seed,
        fingerprint,
        args.persistence_windows,
        args.tail_windows,
    )
    expected_coverage = existing_summary["validation_coverage"] if existing_summary is not None else None
    if best is not None and existing_summary is not None:
        existing_summary["selection_score_formula"] = "100 * ((accuracy - 0.9) + (f1 - 0.87)) / 2"
        existing_summary["video_score_aggregation"] = (
            "max" if args.persistence_windows == 1 and not args.tail_windows else "sustained_max"
        )
        existing_summary["persistence_windows"] = args.persistence_windows
        existing_summary["tail_windows"] = args.tail_windows
        existing_summary["best"] = {**best, "selection_score_percent": selection_score_percent(best)}
        write_summary(args.output_dir, existing_summary)
    if args.rerank_only:
        if best is None:
            raise ValueError("no completed trials to re-rank")
        print(
            f"Best trial {best['trial']}: score={selection_score_percent(best):.4f}%, "
            f"F1={best['validation_f1']:.4f}, accuracy={best['validation_accuracy']:.4f}",
            flush=True,
        )
        return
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
                "--persistence-windows", str(args.persistence_windows),
                "--tail-windows", str(args.tail_windows),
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
            if (
                "test" in metrics or metrics["model_type"] != "temporal"
                or metrics["threshold_method"] != "f1"
                or metrics.get("evaluation_unit") != "video"
                or metrics.get("video_score_aggregation") != (
                    "max" if args.persistence_windows == 1 and not args.tail_windows else "sustained_max"
                )
                or metrics.get("persistence_windows") != args.persistence_windows
                or metrics.get("tail_windows") != args.tail_windows
            ):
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
                "validation_accuracy": validation["accuracy"],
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
                "evaluation_unit": "video",
                "video_score_aggregation": (
                    "max" if args.persistence_windows == 1 and not args.tail_windows else "sustained_max"
                ),
                "persistence_windows": args.persistence_windows,
                "tail_windows": args.tail_windows,
                "seed": args.seed,
                "data_fingerprint": fingerprint,
                "validation_coverage": coverage,
                "selection_score_formula": "100 * ((accuracy - 0.9) + (f1 - 0.87)) / 2",
                "best": {**best, "selection_score_percent": selection_score_percent(best)},
            }
            write_summary(args.output_dir, summary)
            print(
                f"  validation F1={f1:.4f}, accuracy={validation['accuracy']:.4f}, "
                f"score={selection_score_percent(result):.4f}%; "
                f"best F1={best['validation_f1']:.4f}, accuracy={best['validation_accuracy']:.4f}, "
                f"score={selection_score_percent(best):.4f}% "
                f"(trial {best['trial']})",
                flush=True,
            )
    if best is not None:
        print(f"Search complete. Best checkpoint: {args.output_dir / best['trial_dir'] / 'autoencoder.pt'}")


if __name__ == "__main__":
    main()
