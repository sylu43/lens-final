import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from train_autoencoder import (
    Autoencoder,
    TemporalAutoencoder,
    evaluate,
    f1_threshold,
    load_split,
    reconstruction_errors,
    temporal_histories,
    video_scores,
)


class AutoencoderTests(unittest.TestCase):
    def test_scoring_and_metrics_use_video_labels_and_maximum_score(self):
        model = Autoencoder(2, 1)
        for parameter in model.parameters():
            torch.nn.init.zeros_(parameter)
        features = np.array([[0, 0], [1, 1], [2, 2], [1, 1], [2, 2]], dtype=np.float32)
        labels = np.array([0, 0, 0, 1, 0])
        metadata = [
            {"sequence_id": name, "sequence_label": label}
            for name, label in (("adl", "0"), ("fall1", "1"), ("fall1", "1"),
                                ("fall2", "1"), ("adl", "0"))
        ]
        np.testing.assert_allclose(reconstruction_errors(model, features), [0, 1, 4, 1, 4])
        with tempfile.TemporaryDirectory() as directory:
            metrics = evaluate(model, features, labels, metadata, 1.0, Path(directory), "val")
            with (Path(directory) / "val_scores.csv").open(newline="") as file:
                scores = list(csv.DictReader(file))
            with (Path(directory) / "val_video_scores.csv").open(newline="") as file:
                videos = list(csv.DictReader(file))
        self.assertEqual((metrics["videos"], metrics["scored_windows"]), (3, 5))
        self.assertEqual((metrics["true_positive"], metrics["false_negative"]), (1, 1))
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["f1"], 0.5)
        self.assertEqual([row["predicted_anomaly"] for row in scores], ["0", "0", "1", "0", "1"])
        self.assertEqual([(row["sequence_id"], row["scored_windows"], row["predicted_anomaly"])
                          for row in videos], [("adl", "2", "1"), ("fall1", "2", "1"), ("fall2", "1", "0")])

    def test_video_scores_reject_inconsistent_labels_and_preserve_score_dtype(self):
        metadata = [{"sequence_id": "a", "sequence_label": "0"},
                    {"sequence_id": "a", "sequence_label": "1"}]
        with self.assertRaisesRegex(ValueError, "inconsistent sequence label"):
            video_scores(np.array([1, 2], dtype=np.float32), metadata)
        scores, labels, _ = video_scores(
            np.array([0.1, 0.2, 0.3], dtype=np.float32),
            [{"sequence_id": "a", "sequence_label": "1"}, {"sequence_id": "b", "sequence_label": "0"},
             {"sequence_id": "a", "sequence_label": "1"}],
        )
        self.assertEqual(scores.dtype, np.float32)
        np.testing.assert_array_equal(labels, [1, 0])
        self.assertEqual(f1_threshold(scores, labels), float(np.float32(0.2)))

    def test_persistence_ignores_short_spikes(self):
        def rows(name, count):
            return [{"sequence_id": name, "sequence_label": "0", "window_index": str(i)} for i in range(count)]

        errors = np.array([1, 9, 1, 1, 6, 6, 9], dtype=np.float32)
        metadata = rows("spike", 4) + rows("held", 3)
        np.testing.assert_allclose(video_scores(errors, metadata)[0], [9, 9])
        np.testing.assert_allclose(video_scores(errors, metadata, persistence=2)[0], [1, 6])
        np.testing.assert_allclose(video_scores(errors[:1], metadata[:1], persistence=5)[0], [1])

    def test_tail_windows_require_the_video_to_stay_abnormal(self):
        def rows(name, count):
            return [{"sequence_id": name, "sequence_label": "0", "window_index": str(i)} for i in range(count)]

        errors = np.array([1, 9, 9, 1, 1, 9, 9, 9], dtype=np.float32)
        metadata = rows("squat", 5) + rows("fall", 3)
        np.testing.assert_allclose(video_scores(errors, metadata, 2)[0], [9, 9])
        np.testing.assert_allclose(video_scores(errors, metadata, 2, tail_windows=2)[0], [1, 9])
        np.testing.assert_allclose(video_scores(errors, metadata, 1, tail_windows=10)[0], [4.2, 9])

    def test_f1_threshold_handles_tied_scores_and_strict_comparison(self):
        errors = np.array([0.1, 0.3, 0.3, 0.9])
        labels = np.array([0, 1, 0, 1])
        threshold = f1_threshold(errors, labels)
        self.assertEqual(threshold, 0.1)
        np.testing.assert_array_equal(errors > threshold, [False, True, True, True])

    def test_f1_threshold_can_classify_all_and_rejects_missing_class(self):
        errors = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        labels = np.array([1, 0, 1])
        threshold = f1_threshold(errors, labels)
        self.assertTrue(np.all(errors > threshold))
        with self.assertRaisesRegex(ValueError, "both validation label classes"):
            f1_threshold(errors, np.ones(3))

    def test_split_rejects_mismatched_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            np.save(path / "train_features.npy", np.zeros((1, 2)))
            np.save(path / "train_labels.npy", np.array([1]))
            with (path / "train_metadata.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["split", "sequence_id", "sequence_label", "any_event_label"])
                writer.writeheader()
                writer.writerow({"split": "train", "sequence_id": "adl-1", "sequence_label": "0", "any_event_label": "0"})
            with self.assertRaisesRegex(ValueError, "metadata does not match"):
                load_split(path, "train")

    def test_temporal_histories_respect_order_gaps_and_sequence_boundaries(self):
        def row(sequence, index, start):
            return {
                "sequence_id": sequence,
                "sequence_label": "0",
                "window_index": str(index),
                "start_frame": str(start),
                "end_frame": str(start + 59),
            }

        metadata = [
            row("a", 1, 16), row("b", 0, 1), row("a", 0, 1),
            row("a", 2, 31), row("b", 1, 16), row("a", 3, 46),
            row("b", 2, 31), row("a", 4, 80),
        ]
        features = np.arange(16, dtype=np.float32).reshape(8, 2)
        labels = np.array([0, 0, 0, 0, 0, 1, 0, 0])
        histories, targets, rows = temporal_histories(features, labels, metadata, 4, 15, "complete")
        self.assertEqual(histories.shape, (1, 2, 4))
        np.testing.assert_array_equal(histories[0], features[[2, 0, 3, 5]].T)
        np.testing.assert_array_equal(targets, [1])
        self.assertEqual(rows[0]["sequence_id"], "a")
        self.assertEqual(rows[0]["context_start_frame"], "1")
        self.assertEqual(rows[0]["window_index"], "3")

    def test_temporal_model_reconstructs_history_and_scores_latest_window(self):
        model = TemporalAutoencoder(feature_dim=2, latent_dim=1)
        features = np.array([[[1, 2, 3, 4], [2, 4, 6, 8]]], dtype=np.float32)
        self.assertEqual(tuple(model(torch.from_numpy(features)).shape), features.shape)
        for parameter in model.parameters():
            torch.nn.init.zeros_(parameter)
        np.testing.assert_allclose(reconstruction_errors(model, features), [40])

    def test_temporal_histories_reject_missing_and_duplicate_windows(self):
        row = {"sequence_id": "a", "sequence_label": "0", "window_index": "0", "start_frame": "1", "end_frame": "60"}
        features = np.zeros((2, 2), dtype=np.float32)
        labels = np.zeros(2, dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "duplicate window index"):
            temporal_histories(features, labels, [row, row], 2, 15)
        other = {**row, "window_index": "2", "start_frame": "31", "end_frame": "90"}
        with self.assertRaisesRegex(ValueError, "no complete temporal histories"):
            temporal_histories(features, labels, [row, other], 2, 15, "complete")

    def test_repeat_history_covers_starts_gaps_and_short_sequences(self):
        def row(seq, index, start):
            return {"sequence_id": seq, "sequence_label": "0", "window_index": str(index),
                    "start_frame": str(start), "end_frame": str(start + 59)}
        metadata = [row("a", 0, 1), row("b", 0, 1), row("a", 1, 16),
                    row("a", 2, 37), row("a", 3, 52)]
        features = np.arange(5, dtype=np.float32).reshape(5, 1)
        labels = np.array([0, 1, 1, 0, 1])
        histories, targets, rows = temporal_histories(features, labels, metadata, 4, 15)
        self.assertEqual(len(histories), len(features))
        by_window = {(r["sequence_id"], r["window_index"]): (h[0].tolist(), int(y), r)
                     for h, y, r in zip(histories, targets, rows)}
        self.assertEqual(by_window[("a", "0")][0], [0, 0, 0, 0])
        self.assertEqual(by_window[("a", "1")][0], [0, 0, 0, 2])
        self.assertEqual(by_window[("a", "2")][0], [3, 3, 3, 3])
        self.assertEqual(by_window[("a", "3")][0], [3, 3, 3, 4])
        self.assertEqual(by_window[("b", "0")][0], [1, 1, 1, 1])
        self.assertEqual(by_window[("a", "3")][1], 1)
        self.assertEqual(by_window[("a", "3")][2]["context_padding_windows"], "2")


if __name__ == "__main__":
    unittest.main()
