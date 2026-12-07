"""Train an ADL reconstruction model and evaluate fall detection by video."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class Autoencoder(nn.Module):
    def __init__(self, feature_dim: int, latent_dim: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(inputs))


class TemporalAutoencoder(nn.Module):
    def __init__(self, feature_dim: int, latent_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(feature_dim, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(128, latent_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(latent_dim, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(128, feature_dim, kernel_size=3, padding=1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(inputs))


def load_split(data_dir: Path, split: str):
    features = np.load(data_dir / f"{split}_features.npy", allow_pickle=False)
    labels = np.load(data_dir / f"{split}_labels.npy", allow_pickle=False)
    with (data_dir / f"{split}_metadata.csv").open(
        newline="", encoding="utf-8-sig"
    ) as file:
        metadata = list(csv.DictReader(file))
    if features.ndim != 2 or not features.shape[0] or not features.shape[1]:
        raise ValueError(f"{split} features must be a non-empty 2-D array")
    if labels.ndim != 1 or len(labels) != len(features) or len(metadata) != len(features):
        raise ValueError(f"{split} features, labels and metadata must have matching rows")
    if not np.isfinite(features).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError(f"{split} contains non-finite features or non-binary labels")
    for row, label in zip(metadata, labels):
        if row["split"] != split or int(row["any_event_label"]) != int(label):
            raise ValueError(f"{split} metadata does not match labels or split")
        if row["sequence_label"] not in ("0", "1") or not row["sequence_id"]:
            raise ValueError(f"{split} metadata contains invalid sequence information")
    return features.astype(np.float32), labels.astype(np.int64), metadata


def temporal_histories(
    features: np.ndarray,
    labels: np.ndarray,
    metadata: list[dict[str, str]],
    history_length: int,
    stride: int,
    history_policy: str = "repeat",
) -> tuple[np.ndarray, np.ndarray, list[dict[str, str]]]:
    if history_length < 2 or stride <= 0:
        raise ValueError("history length must be at least 2 and stride must be positive")
    if history_policy not in ("repeat", "complete"):
        raise ValueError("history policy must be repeat or complete")
    if features.ndim != 2 or len(features) != len(labels) or len(features) != len(metadata):
        raise ValueError("features, labels and metadata must have matching rows")
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(metadata):
        groups.setdefault(row["sequence_id"], []).append(index)
    histories = []
    targets = []
    target_metadata = []
    for sequence_id, indices in groups.items():
        indices.sort(key=lambda i: int(metadata[i]["window_index"]))
        window_indices = [int(metadata[i]["window_index"]) for i in indices]
        if len(set(window_indices)) != len(window_indices):
            raise ValueError(f"duplicate window index in sequence {sequence_id}")
        if len({metadata[i]["sequence_label"] for i in indices}) != 1:
            raise ValueError(f"inconsistent sequence label in sequence {sequence_id}")
        segment: list[int] = []
        for index in indices:
            row = metadata[index]
            if segment:
                previous = metadata[segment[-1]]
                if (
                    int(row["window_index"]) != int(previous["window_index"]) + 1
                    or int(row["start_frame"]) - int(previous["start_frame"]) != stride
                    or int(row["end_frame"]) - int(previous["end_frame"]) != stride
                ):
                    segment = []
            segment.append(index)
            history = segment[-history_length:]
            padding = history_length - len(history)
            if padding and history_policy == "complete":
                continue
            histories.append(features[[history[0]] * padding + history].T)
            targets.append(labels[index])
            first = metadata[history[0]]
            target_metadata.append({
                **row,
                "context_start_frame": first["start_frame"],
                "context_start_window_index": first["window_index"],
                "context_window_count": str(history_length),
                "context_padding_windows": str(padding),
            })
    if not histories:
        raise ValueError("split contains no complete temporal histories")
    return np.stack(histories), np.asarray(targets, dtype=labels.dtype), target_metadata


def temporal_coverage(
    labels: np.ndarray,
    metadata: list[dict[str, str]],
    targets: np.ndarray,
    target_metadata: list[dict[str, str]],
) -> dict[str, int]:
    return {
        "input_windows": len(labels),
        "scored_windows": len(targets),
        "input_positive_windows": int(np.sum(labels == 1)),
        "scored_positive_windows": int(np.sum(targets == 1)),
        "padded_windows": sum(int(row["context_padding_windows"]) > 0 for row in target_metadata),
        "input_sequences": len({row["sequence_id"] for row in metadata}),
        "scored_sequences": len({row["sequence_id"] for row in target_metadata}),
    }


def reconstruction_errors(model: nn.Module, features: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        inputs = torch.from_numpy(features)
        reconstruction = model(inputs)
        if inputs.ndim == 3:
            reconstruction = reconstruction[:, :, -1]
            inputs = inputs[:, :, -1]
        return ((reconstruction - inputs) ** 2).mean(dim=1).cpu().numpy()


def f1_threshold(errors: np.ndarray, labels: np.ndarray) -> float:
    if errors.ndim != 1 or labels.ndim != 1 or len(errors) != len(labels) or not len(errors):
        raise ValueError("threshold selection requires matching non-empty 1-D scores and labels")
    if not np.isfinite(errors).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("threshold selection requires finite scores and binary labels")
    if not np.any(labels == 0) or not np.any(labels == 1):
        raise ValueError("F1 threshold selection requires both validation label classes")
    scores = errors if np.issubdtype(errors.dtype, np.floating) else errors.astype(np.float64)
    unique_scores = np.unique(scores)
    below_min = np.nextafter(unique_scores[0], np.array(-np.inf, dtype=scores.dtype))
    thresholds = np.concatenate(([below_min], unique_scores))
    best_f1 = -1.0
    best_threshold = float(thresholds[0])
    for threshold in thresholds:
        predicted = errors > threshold
        tp = int(np.sum(predicted & (labels == 1)))
        fp = int(np.sum(predicted & (labels == 0)))
        fn = int(np.sum(~predicted & (labels == 1)))
        f1 = 2 * tp / (2 * tp + fp + fn)
        if f1 >= best_f1:
            best_f1 = f1
            best_threshold = float(threshold)
    return best_threshold


def sustained_score(scores: list[float], indices: list[int | None], persistence: int) -> float:
    """Highest score kept by `persistence` consecutive windows (minimum over the span)."""
    best = -np.inf
    start = 0
    for end in range(1, len(scores) + 1):
        if end == len(scores) or (
            None not in (indices[end], indices[end - 1]) and indices[end] != indices[end - 1] + 1
        ):
            run = scores[start:end]
            span = min(persistence, len(run))
            for i in range(len(run) - span + 1):
                best = max(best, min(run[i:i + span]))
            start = end
    return best


def video_scores(
    errors: np.ndarray, metadata: list[dict[str, str]], persistence: int = 1, tail_windows: int = 0
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    if errors.ndim != 1 or not len(errors) or len(errors) != len(metadata) or not np.isfinite(errors).all():
        raise ValueError("video scoring requires matching non-empty metadata and finite 1-D scores")
    if persistence < 1 or tail_windows < 0:
        raise ValueError("persistence must be at least 1 and tail windows non-negative")
    videos: dict[str, dict] = {}
    windows: dict[str, list[tuple[int | None, float]]] = {}
    for error, row in zip(errors, metadata):
        sequence_id = row["sequence_id"]
        label = row["sequence_label"]
        if not sequence_id or label not in ("0", "1"):
            raise ValueError("video metadata contains invalid sequence information")
        if sequence_id not in videos:
            videos[sequence_id] = {
                "sequence_id": sequence_id, "sequence_label": int(label),
                "scored_windows": 0, "max_reconstruction_error": error,
            }
            windows[sequence_id] = []
        video = videos[sequence_id]
        if video["sequence_label"] != int(label):
            raise ValueError(f"inconsistent sequence label in sequence {sequence_id}")
        video["scored_windows"] += 1
        index = row.get("window_index")
        windows[sequence_id].append((int(index) if index not in (None, "") else None, error))
    for sequence_id, video in videos.items():
        ordered = sorted(windows[sequence_id], key=lambda item: -1 if item[0] is None else item[0])
        sequence_scores = [error for _, error in ordered]
        score = sustained_score(sequence_scores, [index for index, _ in ordered], persistence)
        if tail_windows:
            # A fall stays down; a squat returns to normal, so the end of the video must stay abnormal
            score = min(score, float(np.mean(sequence_scores[-tail_windows:])))
        video["max_reconstruction_error"] = score
    rows = list(videos.values())
    return (
        np.asarray([row["max_reconstruction_error"] for row in rows], dtype=errors.dtype),
        np.asarray([row["sequence_label"] for row in rows], dtype=np.int64),
        rows,
    )


def evaluate(
    model: nn.Module,
    features: np.ndarray,
    labels: np.ndarray,
    metadata: list[dict[str, str]],
    threshold: float,
    output_dir: Path,
    split: str,
    persistence: int = 1,
    tail_windows: int = 0,
) -> dict:
    if labels.ndim != 1 or len(labels) != len(features) or len(metadata) != len(features):
        raise ValueError("features, labels and metadata must have matching rows")
    errors = reconstruction_errors(model, features)
    scores, video_labels, videos = video_scores(errors, metadata, persistence, tail_windows)
    predictions = scores > threshold
    tp = int(np.sum(predictions & (video_labels == 1)))
    fp = int(np.sum(predictions & (video_labels == 0)))
    fn = int(np.sum(~predictions & (video_labels == 1)))
    tn = int(np.sum(~predictions & (video_labels == 0)))
    metrics = {
        "videos": len(video_labels),
        "scored_windows": len(labels),
        "threshold": threshold,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "accuracy": (tp + tn) / len(video_labels),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
    }
    with (output_dir / f"{split}_scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[*metadata[0], "reconstruction_error", "predicted_anomaly"])
        writer.writeheader()
        for row, error in zip(metadata, errors):
            writer.writerow({**row, "reconstruction_error": float(error), "predicted_anomaly": int(error > threshold)})
    with (output_dir / f"{split}_video_scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[*videos[0], "predicted_anomaly"])
        writer.writeheader()
        for row, prediction in zip(videos, predictions):
            writer.writerow({**row, "max_reconstruction_error": float(row["max_reconstruction_error"]),
                             "predicted_anomaly": int(prediction)})
    return metrics


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("Autoencoder_Training_Data"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model", choices=("dense", "temporal"), default="dense")
    parser.add_argument("--history-length", type=positive_int, default=6)
    parser.add_argument("--history-policy", choices=("repeat", "complete"), default="repeat")
    parser.add_argument("--epochs", type=positive_int, default=200)
    parser.add_argument("--patience", type=positive_int, default=20)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--latent-dim", type=positive_int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--threshold-method", choices=("quantile", "f1"), default="quantile")
    parser.add_argument("--threshold-quantile", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--persistence-windows", type=positive_int, default=1,
        help="a video score is the highest score sustained for this many consecutive windows "
             "(1 = plain maximum)",
    )
    parser.add_argument(
        "--tail-windows", type=int, default=0,
        help="also require the mean score of the last N windows of a video to exceed the "
             "threshold, i.e. the person has not recovered (0 = off)",
    )
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if not 0 < args.threshold_quantile < 1:
        parser.error("--threshold-quantile must be between 0 and 1 (exclusive)")
    if args.tail_windows < 0:
        parser.error("--tail-windows must be non-negative")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.model == "temporal" and args.history_length < 2:
        parser.error("--history-length must be at least 2 for the temporal model")
    if args.output_dir is None:
        args.output_dir = Path("temporal_autoencoder_video" if args.model == "temporal" else "autoencoder_video")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_x, train_y, train_meta = load_split(args.data_dir, "train")
    val_x, val_y, val_meta = load_split(args.data_dir, "val")
    if train_x.shape[1] != val_x.shape[1]:
        raise ValueError("training and validation feature dimensions differ")
    if np.any(train_y != 0) or any(row["sequence_label"] != "0" for row in train_meta):
        raise ValueError("training data must contain only ADL sequences with normal labels")
    train_ids = {row["sequence_id"] for row in train_meta}
    val_ids = {row["sequence_id"] for row in val_meta}
    if train_ids & val_ids:
        raise ValueError("training and validation sequences overlap")
    stride = None
    coverage = {}
    if args.model == "temporal":
        with (args.data_dir / "preprocessing_config.json").open(encoding="utf-8") as file:
            stride = json.load(file)["stride"]
        if not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0:
            raise ValueError("preprocessing stride must be a positive integer")
        for split, features, labels, metadata in (
            ("train", train_x, train_y, train_meta),
            ("val", val_x, val_y, val_meta),
        ):
            histories, targets, target_meta = temporal_histories(
                features, labels, metadata, args.history_length, stride, args.history_policy
            )
            coverage[split] = temporal_coverage(labels, metadata, targets, target_meta)
            if split == "train":
                train_x, train_y, train_meta = histories, targets, target_meta
            else:
                val_x, val_y, val_meta = histories, targets, target_meta
            print(f"{split} temporal coverage: {coverage[split]}", flush=True)
    val_adl = val_x[np.array([row["sequence_label"] == "0" for row in val_meta])]
    if not len(val_adl):
        raise ValueError("validation split must contain ADL sequences")

    model = (
        TemporalAutoencoder(train_x.shape[1], args.latent_dim)
        if args.model == "temporal"
        else Autoencoder(train_x.shape[1], args.latent_dim)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x)),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for (batch,) in loader:
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(batch), batch)
            if not torch.isfinite(loss):
                raise ValueError("training loss is not finite")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        val_loss = float(reconstruction_errors(model, val_adl).mean())
        if not np.isfinite(val_loss):
            raise ValueError("validation loss is not finite")
        print(f"epoch {epoch:03d} train_mse={total_loss / len(train_x):.6f} val_adl_mse={val_loss:.6f}", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("training did not produce a valid model")
    model.load_state_dict(best_state)
    val_scores, val_video_labels, _ = video_scores(
        reconstruction_errors(model, val_x), val_meta, args.persistence_windows, args.tail_windows
    )
    if args.threshold_method == "f1":
        threshold = f1_threshold(val_scores, val_video_labels)
    else:
        threshold = float(np.quantile(val_scores[val_video_labels == 0], args.threshold_quantile))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "best_epoch": best_epoch,
        "best_validation_adl_mse": best_loss,
        "threshold_method": args.threshold_method,
        "threshold_quantile": args.threshold_quantile if args.threshold_method == "quantile" else None,
        "model_type": args.model,
        "evaluation_unit": "video",
        "video_score_aggregation": "max" if args.persistence_windows == 1 and not args.tail_windows else "sustained_max",
        "persistence_windows": args.persistence_windows,
        "tail_windows": args.tail_windows,
        "validation": evaluate(model, val_x, val_y, val_meta, threshold, args.output_dir, "val", args.persistence_windows, args.tail_windows),
    }
    if args.model == "temporal":
        results["train"] = evaluate(model, train_x, train_y, train_meta, threshold, args.output_dir, "train", args.persistence_windows, args.tail_windows)
    if args.evaluate_test:
        test_x, test_y, test_meta = load_split(args.data_dir, "test")
        if test_x.shape[1] != train_x.shape[1]:
            raise ValueError("test and training feature dimensions differ")
        if {row["sequence_id"] for row in test_meta} & (train_ids | val_ids):
            raise ValueError("test sequences overlap with training or validation")
        if args.model == "temporal":
            if stride is None:
                raise RuntimeError("temporal stride was not loaded")
            histories, targets, target_meta = temporal_histories(
                test_x, test_y, test_meta, args.history_length, stride, args.history_policy
            )
            coverage["test"] = temporal_coverage(test_y, test_meta, targets, target_meta)
            test_x, test_y, test_meta = histories, targets, target_meta
        results["test"] = evaluate(model, test_x, test_y, test_meta, threshold, args.output_dir, "test", args.persistence_windows, args.tail_windows)
    if args.model == "temporal":
        results["history_policy"] = args.history_policy
        results["temporal_coverage"] = coverage
    torch.save(
        {
            "model_state_dict": best_state,
            "feature_dim": train_x.shape[1],
            "latent_dim": args.latent_dim,
            "model_type": args.model,
            "history_length": args.history_length if args.model == "temporal" else None,
            "history_policy": args.history_policy if args.model == "temporal" else None,
            "stride": stride,
            "threshold": threshold,
            "threshold_method": args.threshold_method,
            "threshold_quantile": args.threshold_quantile if args.threshold_method == "quantile" else None,
            "evaluation_unit": "video",
            "video_score_aggregation": "max" if args.persistence_windows == 1 and not args.tail_windows else "sustained_max",
            "persistence_windows": args.persistence_windows,
            "tail_windows": args.tail_windows,
            "seed": args.seed,
        },
        args.output_dir / "autoencoder.pt",
    )
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
