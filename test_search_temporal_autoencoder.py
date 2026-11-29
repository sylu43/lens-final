import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from search_temporal_autoencoder import configurations, rank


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

    def test_ranking_prioritizes_f1_then_lower_adl_loss(self):
        best = {"validation_f1": 0.5, "best_validation_adl_mse": 0.2}
        self.assertGreater(rank(best), rank({"validation_f1": 0.5, "best_validation_adl_mse": 0.3}))
        self.assertGreater(rank(best), rank({"validation_f1": 0.4, "best_validation_adl_mse": 0.1}))

    def test_summary_and_results_include_validation_accuracy(self):
        project = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "search"
            subprocess.run(
                [
                    sys.executable, str(project / "search_temporal_autoencoder.py"),
                    "--data-dir", str(project / "Autoencoder_Training_Data"),
                    "--output-dir", str(output), "--trials", "1", "--epochs-range", "1", "1",
                    "--learning-rate-range", "0.001", "0.001", "--batch-size-range", "32", "32",
                    "--latent-dim-range", "16", "16", "--patience-range", "2", "2",
                ],
                check=True, stdout=subprocess.DEVNULL,
            )
            summary = json.loads((output / "summary.json").read_text())
            metrics = json.loads((output / "trial_001" / "metrics.json").read_text())["validation"]
            with (output / "results.csv").open(newline="") as file:
                row = next(csv.DictReader(file))
            expected = (metrics["true_positive"] + metrics["true_negative"]) / metrics["windows"]
            self.assertEqual(summary["best"]["validation_accuracy"], expected)
            self.assertEqual(float(row["validation_accuracy"]), expected)

    def test_v2_defaults_train_and_search_without_touching_old_outputs(self):
        project = Path(__file__).resolve().parent
        data = project / "Autoencoder_Training_Data"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("autoencoder_output", "temporal_autoencoder_full", "temporal_search_full"):
                old_output = root / name
                old_output.mkdir()
                (old_output / "marker").write_text("old results")
            for model in ("dense", "temporal"):
                subprocess.run(
                    [sys.executable, str(project / "train_autoencoder.py"),
                     "--data-dir", str(data), "--model", model, "--epochs", "1"],
                    cwd=root, check=True, stdout=subprocess.DEVNULL,
                )
                output = root / ("autoencoder_v2" if model == "dense" else "temporal_autoencoder_v2")
                metrics = json.loads((output / "metrics.json").read_text())
                self.assertEqual(metrics["validation"]["windows"], 126)
                self.assertNotIn("test", metrics)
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
            summary = json.loads((root / "temporal_search_v2" / "summary.json").read_text())
            self.assertEqual(summary["trials_completed"], 1)
            self.assertEqual(summary["validation_coverage"]["scored_windows"], 126)
            for name in ("autoencoder_output", "temporal_autoencoder_full", "temporal_search_full"):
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
            best_row = max(rows, key=lambda row: (float(row["validation_f1"]), -float(row["best_validation_adl_mse"])))
            self.assertEqual(summary["best"]["trial"], int(best_row["trial"]))
            self.assertGreaterEqual(rank(summary["best"]), rank(first["best"]))
            saved_summary = (output / "summary.json").read_bytes()
            (data / "val_labels.npy").write_bytes(b"changed")
            failed = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("different training or validation data", failed.stderr)
            self.assertEqual((output / "summary.json").read_bytes(), saved_summary)
            self.assertFalse((output / ".search.lock").exists())


if __name__ == "__main__":
    unittest.main()
