import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from search_temporal_autoencoder import FIELDS, configurations, data_fingerprint, rank, selection_score_percent
from train_autoencoder import f1_threshold


class SearchTests(unittest.TestCase):
    def test_configurations_are_random_in_range_unique_and_reproducible(self):
        ranges = {
            "epochs": (10, 20), "learning_rate": (1e-4, 1e-2), "batch_size": (8, 64),
            "latent_dim": (8, 32), "patience": (5, 10),
        }
        first = list(configurations(ranges, 30, 42))
        self.assertEqual(first, list(configurations(ranges, 30, 42)))
        self.assertEqual(len({tuple(item.values()) for item in first}), 30)
        self.assertGreater(len({item["learning_rate"] for item in first}), 25)
        for item in first:
            for name, (low, high) in ranges.items():
                self.assertTrue(low <= item[name] <= high)
        excluded = {tuple(first[0].values())}
        self.assertNotIn(first[0], list(configurations(ranges, 30, 42, excluded)))
        tiny = {name: (1, 1) for name in ranges} | {"learning_rate": (0.001, 0.001)}
        with self.assertRaisesRegex(ValueError, "widen"):
            list(configurations(tiny, 2, 42))

    def test_ranking_uses_requested_score_then_lower_adl_loss(self):
        baseline = {"validation_f1": 0.87, "validation_accuracy": 0.9, "best_validation_adl_mse": 0.2}
        self.assertAlmostEqual(selection_score_percent(baseline), 0.0)
        higher = {"validation_f1": 0.90, "validation_accuracy": 0.94, "best_validation_adl_mse": 0.3}
        self.assertAlmostEqual(selection_score_percent(higher), 3.5)
        self.assertGreater(rank(higher), rank({**baseline, "validation_f1": 0.93, "validation_accuracy": 0.85}))
        self.assertGreater(rank(baseline), rank({**baseline, "best_validation_adl_mse": 0.3}))
        self.assertLess(selection_score_percent({**baseline, "validation_accuracy": 0.8}), 0)

    def test_summary_and_results_include_validation_accuracy(self):
        project = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "search"
            process = subprocess.run(
                [
                    sys.executable, str(project / "search_temporal_autoencoder.py"),
                    "--data-dir", str(project / "Autoencoder_Training_Data"),
                    "--output-dir", str(output), "--trials", "1", "--epochs-range", "1", "1",
                    "--persistence-windows", "2", "--tail-windows", "3",
                    "--learning-rate-range", "0.001", "0.001", "--batch-size-range", "32", "32",
                    "--latent-dim-range", "16", "16", "--patience-range", "2", "2",
                ],
                check=True, capture_output=True, text=True,
            )
            summary = json.loads((output / "summary.json").read_text())
            metrics = json.loads((output / "trial_001" / "metrics.json").read_text())["validation"]
            with (output / "results.csv").open(newline="") as file:
                row = next(csv.DictReader(file))
            expected = (metrics["true_positive"] + metrics["true_negative"]) / metrics["videos"]
            self.assertEqual(summary["best"]["validation_accuracy"], expected)
            self.assertEqual(float(row["validation_accuracy"]), expected)
            self.assertIn(f"validation F1={metrics['f1']:.4f}, accuracy={expected:.4f}", process.stdout)
            self.assertIn(f"best F1={metrics['f1']:.4f}, accuracy={expected:.4f}", process.stdout)
            self.assertAlmostEqual(summary["best"]["selection_score_percent"], 100 * ((expected - 0.9) + (metrics["f1"] - 0.87)) / 2)
            self.assertIn(f"score={summary['best']['selection_score_percent']:.4f}%", process.stdout)
            self.assertEqual(summary["evaluation_unit"], "video")
            self.assertEqual(summary["video_score_aggregation"], "sustained_max")
            self.assertEqual(summary["persistence_windows"], 2)
            self.assertEqual(summary["tail_windows"], 3)
            trial_metrics = json.loads((output / "trial_001" / "metrics.json").read_text())
            self.assertEqual(trial_metrics["persistence_windows"], 2)
            self.assertEqual(trial_metrics["tail_windows"], 3)
            with (output / "trial_001" / "val_video_scores.csv").open(newline="") as file:
                videos = list(csv.DictReader(file))
            self.assertEqual(len(videos), 21)
            scores = np.array([float(video["max_reconstruction_error"]) for video in videos], dtype=np.float32)
            labels = np.array([int(video["sequence_label"]) for video in videos])
            self.assertEqual(metrics["threshold"], f1_threshold(scores, labels))
            self.assertEqual(float(row["validation_f1"]), metrics["f1"])

    def test_v2_defaults_train_and_search_without_touching_old_outputs(self):
        project = Path(__file__).resolve().parent
        data = project / "Autoencoder_Training_Data"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("autoencoder_v2", "temporal_autoencoder_v2", "temporal_search_v2"):
                old_output = root / name
                old_output.mkdir()
                (old_output / "marker").write_text("old results")
            for model in ("dense", "temporal"):
                subprocess.run(
                    [sys.executable, str(project / "train_autoencoder.py"),
                     "--data-dir", str(data), "--model", model, "--epochs", "1"],
                    cwd=root, check=True, stdout=subprocess.DEVNULL,
                )
                output = root / ("autoencoder_video" if model == "dense" else "temporal_autoencoder_video")
                metrics = json.loads((output / "metrics.json").read_text())
                self.assertEqual(metrics["validation"]["videos"], 21)
                self.assertEqual(metrics["validation"]["scored_windows"], 126)
                self.assertNotIn("test", metrics)
                with (output / "val_video_scores.csv").open(newline="") as file:
                    videos = list(csv.DictReader(file))
                adl_scores = np.array(
                    [float(row["max_reconstruction_error"]) for row in videos if row["sequence_label"] == "0"],
                    dtype=np.float32,
                )
                self.assertEqual(metrics["validation"]["threshold"], float(np.quantile(adl_scores, 0.95)))
                if model == "temporal":
                    self.assertEqual(metrics["temporal_coverage"]["train"]["scored_windows"], 316)
                    self.assertEqual(metrics["temporal_coverage"]["val"]["scored_windows"], 126)
            subprocess.run(
                [sys.executable, str(project / "search_temporal_autoencoder.py"),
                 "--data-dir", str(data), "--trials", "1", "--epochs-range", "1", "1",
                 "--learning-rate-range", "0.001", "0.001", "--batch-size-range", "32", "32",
                 "--latent-dim-range", "16", "16", "--patience-range", "2", "2"],
                cwd=root, check=True, stdout=subprocess.DEVNULL,
            )
            summary = json.loads((root / "temporal_search_video" / "summary.json").read_text())
            self.assertEqual(summary["trials_completed"], 1)
            self.assertEqual(summary["validation_coverage"]["scored_windows"], 126)
            for name in ("autoencoder_v2", "temporal_autoencoder_v2", "temporal_search_v2"):
                self.assertEqual((root / name / "marker").read_text(), "old results")

    def test_existing_search_appends_and_preserves_best_and_old_files(self):
        project = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "search"
            data = Path(directory) / "data"
            shutil.copytree(project / "Autoencoder_Training_Data", data)
            command = [
                sys.executable, str(project / "search_temporal_autoencoder.py"),
                "--data-dir", str(data), "--output-dir", str(output),
                "--trials", "1", "--epochs-range", "1", "2",
                "--learning-rate-range", "0.001", "0.001", "--batch-size-range", "32", "32",
                "--latent-dim-range", "16", "16", "--patience-range", "2", "2",
            ]
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
            first = json.loads((output / "summary.json").read_text())
            original_checkpoint = (output / "trial_001" / "autoencoder.pt").read_bytes()
            mismatch = subprocess.run(
                command + ["--persistence-windows", "2"], capture_output=True, text=True
            )
            self.assertNotEqual(mismatch.returncode, 0)
            self.assertIn("different video scoring", mismatch.stderr)
            (output / "trial_002").mkdir()
            (output / "trial_002" / "training.log").write_text("interrupted")
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
            summary = json.loads((output / "summary.json").read_text())
            with (output / "results.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row["trial"] for row in rows], ["1", "3"])
            self.assertEqual((output / "trial_002" / "training.log").read_text(), "interrupted")
            self.assertNotEqual(rows[0]["epochs"], rows[1]["epochs"])
            self.assertEqual(summary["trials_completed"], 2)
            self.assertEqual((output / "trial_001" / "autoencoder.pt").read_bytes(), original_checkpoint)
            best_row = max(rows, key=lambda row: (
                100 * ((float(row["validation_accuracy"]) - 0.9) + (float(row["validation_f1"]) - 0.87)) / 2,
                -float(row["best_validation_adl_mse"]),
            ))
            self.assertEqual(summary["best"]["trial"], int(best_row["trial"]))
            self.assertGreaterEqual(rank(summary["best"]), rank(first["best"]))
            saved_summary = (output / "summary.json").read_bytes()
            (data / "val_labels.npy").write_bytes(b"changed")
            failed = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("different training or validation data", failed.stderr)
            self.assertEqual((output / "summary.json").read_bytes(), saved_summary)
            self.assertFalse((output / ".search.lock").exists())

    def test_rerank_existing_trials_without_training_or_changing_results(self):
        project = Path(__file__).resolve().parent
        data = project / "Autoencoder_Training_Data"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            rows = []
            for trial, f1, accuracy in ((1, 0.95, 0.70), (2, 0.80, 0.90)):
                trial_dir = output / f"trial_{trial:03d}"
                trial_dir.mkdir()
                (trial_dir / "autoencoder.pt").write_bytes(b"checkpoint")
                rows.append(dict(zip(FIELDS, [
                    trial, 1, 0.001, 32, 16, 2, 1, 0.2, f1, 0.8, 0.8, 0.8, accuracy, 0.1, trial_dir.name,
                ])))
            with (output / "results.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            summary_path = output / "summary.json"
            summary_path.write_text(json.dumps({
                "history_length": 6, "history_policy": "repeat", "seed": 42,
                "evaluation_unit": "video", "video_score_aggregation": "max",
                "data_fingerprint": data_fingerprint(data), "validation_coverage": {},
                "trials_completed": 2, "trials_requested": 2, "best": rows[0],
            }))
            original_results = (output / "results.csv").read_bytes()
            process = subprocess.run(
                [sys.executable, str(project / "search_temporal_autoencoder.py"),
                 "--data-dir", str(data), "--output-dir", str(output), "--rerank-only"],
                check=True, capture_output=True, text=True,
            )
            summary = json.loads(summary_path.read_text())
            self.assertEqual(summary["best"]["trial"], 2)
            self.assertAlmostEqual(summary["best"]["selection_score_percent"], -3.5)
            self.assertIn("Best trial 2:", process.stdout)
            self.assertEqual((output / "results.csv").read_bytes(), original_results)
            self.assertEqual((output / "trial_001" / "autoencoder.pt").read_bytes(), b"checkpoint")
            self.assertEqual((output / "trial_002" / "autoencoder.pt").read_bytes(), b"checkpoint")

    def test_existing_window_level_search_is_rejected(self):
        project = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "search"
            command = [
                sys.executable, str(project / "search_temporal_autoencoder.py"),
                "--data-dir", str(project / "Autoencoder_Training_Data"), "--output-dir", str(output),
                "--trials", "1", "--epochs-range", "1", "1",
                "--learning-rate-range", "0.001", "0.001", "--batch-size-range", "32", "32",
                "--latent-dim-range", "16", "16", "--patience-range", "2", "2",
            ]
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
            summary_path = output / "summary.json"
            summary = json.loads(summary_path.read_text())
            del summary["evaluation_unit"]
            del summary["video_score_aggregation"]
            summary_path.write_text(json.dumps(summary))
            old_summary = summary_path.read_bytes()
            old_results = (output / "results.csv").read_bytes()
            failed = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("incompatible evaluation", failed.stderr)
            self.assertEqual(summary_path.read_bytes(), old_summary)
            self.assertEqual((output / "results.csv").read_bytes(), old_results)
            self.assertFalse((output / ".search.lock").exists())


if __name__ == "__main__":
    unittest.main()
