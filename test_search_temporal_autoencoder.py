import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from search_temporal_autoencoder import configurations, rank


class SearchTests(unittest.TestCase):
    def test_configurations_are_unique_and_reproducible(self):
        args = ([10, 20], [0.001, 0.01], [16], [32], [10], 4, 42)
        first = configurations(*args)
        self.assertEqual(first, configurations(*args))
        self.assertEqual(len({(item["epochs"], item["learning_rate"]) for item in first}), 4)
        with self.assertRaisesRegex(ValueError, "only 4 unique"):
            configurations(*args[:-2], 5, 42)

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
                    "--output-dir", str(output), "--trials", "1", "--epochs", "1",
                    "--learning-rates", "0.001", "--batch-sizes", "32",
                    "--latent-dims", "16", "--patiences", "2",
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


if __name__ == "__main__":
    unittest.main()
