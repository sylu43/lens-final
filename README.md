# Fall detection autoencoder

This project trains a dense autoencoder on the precomputed 256-dimensional
ST-GCN features in `Autoencoder_Training_Data`. It learns to reconstruct ADL
windows; a large mean squared reconstruction error is treated as anomalous.
It does not extract poses or features from images.

An alternative temporal 1D-CNN autoencoder is available as described below.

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
`autoencoder_output/`. The supplied `*_features.npy` files are already
standardized using training data; do not standardize them again.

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
  --output-dir autoencoder_tuned --evaluate-test
```

Different `--latent-dim` values can be compared using the validation F1 in
each output's `metrics.json`; model epochs still use ADL validation loss for
early stopping. Compare configurations without `--evaluate-test` first, then
evaluate only the chosen configuration. On this dataset, latent dimensions 8,
16, 32, and 64 were compared; 64 had the highest validation F1 (0.647). Its
test recall was 44/47 (0.936), with 31/69 (0.449) negative windows flagged.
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

No padding or interpolation is used to fill missing history: the first three
windows of each sequence, sequences with fewer than four windows, and histories
crossing an index gap or a frame offset other than exactly 15 are not scored.
Some input sequences have irregularly spaced end windows, which this strict
rule also excludes. The output's `metrics.json` reports window and sequence
coverage, including how many positive windows are excluded. Per-window CSV
rows include the context's starting frame and index.
The checkpoint stores `model_type`, `history_length` and `stride` in addition
to the learned weights and threshold. Use the same feature scaling, window
spacing, history length and latest-window scoring for inference.

Temporal outputs default to `temporal_autoencoder_output/`, leaving the dense
model's output unchanged. The F1 threshold uses validation labels; omit
`--threshold-method f1` for the default ADL 95th-percentile threshold.
Compare models on the same scored windows: temporal and dense metrics over
their default outputs cover different populations.

## Search temporal training parameters

Run 50 randomly sampled, unique configurations with:

```sh
python search_temporal_autoencoder.py
```

The search varies maximum epochs, learning rate, batch size, latent channels,
and early-stopping patience. It uses the current six-window history by default;
set `--history-length 4` to use the four-window setup above. History length
stays fixed within a search so all trials score the same validation windows.
Use `--help` to change the number of trials, output directory, or candidate
values. For example, `--trials 10 --epochs 60 120 --learning-rates 0.001 0.003`.
The search seed also fixes the training seed, allowing runs to be reproduced.

Outputs are saved after each completed trial in `temporal_search/`: `results.csv`
contains all trial metrics and `summary.json` identifies the best trial.
Each trial directory contains its training log, model checkpoint, validation
scores, and metrics. The highest validation F1 wins; ties use lower validation
ADL reconstruction loss. The summary and results also report validation
accuracy on the scored windows; accuracy does not determine the winner. Epochs
are maximums: training can stop early, and
the selected epoch minimizes validation ADL loss. The search stops with an
error if a trial fails and preserves already completed results. Press Ctrl-C
to stop early. Use a new `--output-dir` for each search; existing output
directories are not overwritten.

The search never loads test data. Its best validation F1 is optimistic: both
threshold and hyperparameters are chosen on the same small, overlapping
validation set with provisional labels. Six-window histories score only a
subset of sequences and windows; check `validation_coverage` in the summary.
Use an independent dataset to assess generalization.

**Important:** The dataset configuration identifies event labels as
`provisional_depth_frame_index`. Validation/test precision and recall are
window-level comparisons against those provisional labels, not verified
clinical fall-detection performance. Windows overlap, and a high anomaly
score can also have causes other than a fall. Check RGB/depth alignment and
validate on independent subjects and data before any safety-critical use.
