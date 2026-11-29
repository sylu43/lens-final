# Fall detection autoencoder

This project trains a dense autoencoder on the precomputed 256-dimensional
ST-GCN V2 features in `Autoencoder_Training_Data`. It learns to reconstruct ADL
windows; a large mean squared reconstruction error is treated as anomalous.
It does not extract poses or features from images.

An alternative temporal 1D-CNN autoencoder is available as described below.
V2 uses centered valid XY coordinates and zero padding before feature extraction.
Its `*_v2_window_quality.csv` files are supplemental diagnostics; training
and evaluation currently use every window without quality-based filtering.

## Setup and training

Use Python 3.14 and install the dependencies in a virtual environment:

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_autoencoder.py
```

By default, the script trains only on the provided training split, selects the
best epoch by ADL-only validation reconstruction loss, and sets the anomaly
threshold to the 95th percentile of validation ADL reconstruction errors.
It writes a checkpoint, per-window validation scores, and metrics to
`autoencoder_v2/`. The supplied `*_features.npy` files are already
standardized using training data; do not standardize them again.
Use the V2 scaler and preprocessing pipeline with V2 checkpoints; the earlier
dataset, scaler, checkpoints, and thresholds are not interchangeable with V2.

After making model and threshold choices, evaluate the held-out test split:

```sh
python train_autoencoder.py --evaluate-test
```

This retrains the model with the same seed before evaluating the test split;
test data is never used for training, early stopping, or threshold selection.
Use `python train_autoencoder.py --help` for the data/output paths and training
parameters. To change the acceptable validation ADL false-positive rate, use
`--threshold-quantile` (for example, `0.99`).

## Tune for validation F1

The optional F1 threshold uses both positive and negative validation window
labels to choose the reconstruction-error threshold with the highest
window-level F1. When thresholds tie, it chooses the higher threshold.
For example:

```sh
python train_autoencoder.py --latent-dim 64 --threshold-method f1 \
  --output-dir autoencoder_tuned_v2 --evaluate-test
```

Different `--latent-dim` values can be compared using the validation F1 in
each output's `metrics.json`; model epochs still use ADL validation loss for
early stopping. Compare configurations without `--evaluate-test` first, then
evaluate only the chosen configuration. On the earlier, pre-V2 dataset, latent
dimensions 8, 16, 32, and 64 were compared; 64 had the highest validation F1
(0.647). Its test recall was 44/47 (0.936), with 31/69 (0.449) negative
windows flagged. These historical figures do not evaluate V2.
The F1-selected threshold can produce many more
false alarms than the ADL-quantile threshold. Validation F1 is optimistic
because the threshold and model configuration are selected on those same
windows; overlapping windows and provisional labels further limit its meaning.
The test split was already inspected during baseline development, so it is not
a fully independent estimate after repeated experimentation. Use a new,
independent dataset for final assessment.

The checkpoint contains model weights, feature dimension, architecture,
threshold, and seed. Inputs to the model must use the same feature extraction
and train-only scaling as the provided data. For new raw features, use the
provided `feature_scaler.npz` and preprocessing configuration, preserving
their original feature order and conventions.

## Temporal 1D-CNN autoencoder

```sh
python train_autoencoder.py --model temporal --history-length 4 \
  --latent-dim 64 --threshold-method f1 --evaluate-test
```

The temporal model groups four consecutive feature windows from the same
sequence, with the 15-frame spacing specified in the preprocessing config.
The input has shape `(batch, 256 features, 4 time steps)`. Its encoder uses
two 1D convolution layers over time, compressing 256 channels to 128 and then
64; its two-layer convolutional decoder reconstructs the full history. The
training loss covers the full reconstruction, while the anomaly score and
label correspond to the **latest** window only. All context is at or before
that window; no later windows are used. Four 60-frame windows spaced 15 frames
apart span 105 frames.

By default, every window is scored. At the start of a sequence or after an
index gap or a frame offset other than exactly 15, history starts again. If
there are fewer than four consecutive windows, the earliest available window
is repeated on the left. No future windows or other sequences are used.
The output's `metrics.json` reports coverage and the number of padded
windows; CSV rows include the context start and padding count. Training scores
are in-sample, not an independent evaluation.

The checkpoint stores `model_type`, `history_length`, `history_policy` and
`stride` along with the weights and threshold. Use the same feature scaling,
history policy, spacing and latest-window scoring for inference. Checkpoints
created before `history_policy` was introduced used `complete` histories and
their thresholds must not be used with repeat-padded inputs. Use
`--history-policy complete` to reproduce the earlier strict behavior.

Temporal outputs default to `temporal_autoencoder_v2/`, leaving previous
outputs unchanged. The F1 threshold uses validation labels; omit
`--threshold-method f1` for the default ADL 95th-percentile threshold.
Compare models on the same scored windows: repeat-padding and dense evaluation
cover all windows, while complete-history evaluation excludes some windows.

## Search temporal training parameters

Brute-force random search: with no `--trials`, it keeps training new random,
unique configurations until you press Ctrl-C. Use `--trials 50` for a fixed count.

```sh
python search_temporal_autoencoder.py
```

Each parameter is drawn at random from a range (learning rate log-uniformly;
the others as integers): maximum epochs, learning rate, batch size, latent
channels, and early-stopping patience. It uses the current six-window history by default;
set `--history-length 4` to use the four-window setup above. History length
stays fixed within a search so all trials score the same validation windows.
Use `--help` to change the output directory or ranges. For example,
`--trials 10 --epochs-range 60 120 --learning-rate-range 0.0005 0.005`.
The search seed also fixes the training seed, allowing runs to be reproduced.

Outputs are saved after each completed trial in `temporal_search_v2/`: `results.csv`
contains all trial metrics and `summary.json` identifies the best trial.
Each trial directory contains its training log, model checkpoint, validation
scores, and metrics. The highest validation F1 wins; ties use lower validation
ADL reconstruction loss. The summary and results also report validation
accuracy on the scored windows; accuracy does not determine the winner. Epochs
are maximums: training can stop early, and
the selected epoch minimizes validation ADL loss. The search stops with an
error if a trial fails and preserves already completed results. Press Ctrl-C
to stop early; finished trials are kept. Reusing an output directory appends new configurations
and keeps all previous trial directories. It skips configurations already tried
and updates the best result only when F1 improves (or F1 ties and ADL loss is
lower). If untried configurations cannot be found, widen the ranges.
Previously failed trial directories remain untouched and their IDs are skipped.
Only one search may use a directory at a time; a stale `.search.lock` after a
crash must be removed manually after confirming that no search is running.

To keep comparisons meaningful, subsequent runs must use the same seed,
history length and training/validation data. New summaries record a data
fingerprint. For legacy searches without one, the best checkpoint's saved
validation scores are checked against the current data; the original training
data cannot be independently verified. Use a different output directory if
the data or preprocessing changes. The V2 default keeps old searches in
`temporal_search_full/` separate rather than comparing results across datasets.

The search never loads test data. Its best validation F1 is optimistic: both
threshold and hyperparameters are chosen on the same small, overlapping
validation set with provisional labels. The search uses repeat padding and scores all
windows; `validation_coverage` reports how many needed padding. Earlier results
in `temporal_search/` used complete histories and cannot be compared directly.
Use an independent dataset to assess generalization.

**Important:** The dataset configuration identifies event labels as
`provisional_depth_frame_index`. Validation/test precision and recall are
window-level comparisons against those provisional labels, not verified
clinical fall-detection performance. Windows overlap, and a high anomaly
score can also have causes other than a fall. Check RGB/depth alignment and
validate on independent subjects and data before any safety-critical use.
