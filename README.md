# Fall detection autoencoder

This project trains a dense autoencoder on the precomputed 256-dimensional
ST-GCN V2 features in `Autoencoder_Training_Data`. It learns to reconstruct ADL
windows; a large mean squared reconstruction error is treated as anomalous.
It does not extract poses or features from images.
Evaluation groups windows by `sequence_id` (one video), uses the maximum
window reconstruction error as the video score, and compares it with the
video's `sequence_label`. A video is flagged if any scored window exceeds the
threshold, even if that window is outside the annotated fall event.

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
best epoch by mean ADL-window validation reconstruction loss, and sets the
anomaly threshold to the 95th percentile of validation ADL **video maximum**
scores. It writes a checkpoint, per-window and per-video validation scores,
and video-level metrics to `autoencoder_video/`. The supplied `*_features.npy` files are already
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
parameters. To change the validation ADL video-score quantile, use
`--threshold-quantile` (for example, `0.99`); with few validation videos,
this does not guarantee a particular future false-positive rate.

## Tune for validation F1

The optional F1 threshold uses positive and negative validation video labels
and maximum scores to choose the threshold with the highest video-level F1.
When thresholds tie, it chooses the higher threshold.
For example:

```sh
python train_autoencoder.py --latent-dim 64 --threshold-method f1 \
  --output-dir autoencoder_video --evaluate-test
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
videos.
The test split was already inspected during baseline development, so it is not
a fully independent estimate after repeated experimentation. Use a new,
independent dataset for final assessment.

The checkpoint contains model weights, feature dimension, architecture,
threshold, and seed. Inputs to the model must use the same feature extraction
and train-only scaling as the provided data. For new raw features, use the
provided `feature_scaler.npz` and preprocessing configuration, preserving
their original feature order and conventions.

## Ignore brief spikes (squats, crouching)

Brief, fast movements such as squatting can briefly look like a fall. By
default a video is flagged by its single highest window score. With
`--persistence-windows K`, a video score is instead the highest score that is
sustained for `K` consecutive windows (the maximum over time of the minimum
score within each `K`-window span), so a one- or two-window spike is ignored.
Videos shorter than `K` windows use all their windows. The same rule is used to
choose the threshold and to evaluate every split, and `metrics.json` records
`persistence_windows` (`video_score_aggregation` becomes `sustained_max`).
`K=1` is the original plain maximum. Each window spans 60 frames and windows
start every 15 frames, so `K=3` requires the anomaly to last about 90
frames (60 + 2 x 15); choose `K` using validation videos that include squats.
The temporal search accepts the same setting through `--persistence-windows`.

### Require the person to stay down

`--tail-windows N` additionally requires the mean score of the last `N` windows
of a video to be abnormal: the video score is the smaller of the sustained score
above and that tail mean. A fall ends with the person lying down, so the tail
stays high; a squat ends with the person standing up again, so the tail drops.
The default `0` disables it. It uses only the autoencoder scores (there are no
pose keypoints in this repository), so it is a proxy for a lying-posture check,
not a measurement of one. It can miss a fall where the person gets up quickly or
a squat video that ends while still squatting; tune `N` on validation videos.
The temporal search accepts this setting through `--tail-windows`. For example:

```sh
python search_temporal_autoencoder.py --persistence-windows 3 --tail-windows 2 \
  --output-dir temporal_search_persistent
```

Use a new output directory when changing either scoring option; a search can
only resume with the same video-scoring settings.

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
training loss covers the full reconstruction, while each window anomaly score
corresponds to the **latest** window only. All context is at or before
that window; no later windows are used. Four 60-frame windows spaced 15 frames
apart span 105 frames.

By default, every window is scored. At the start of a sequence or after an
index gap or a frame offset other than exactly 15, history starts again. If
there are fewer than four consecutive windows, the earliest available window
is repeated on the left. No future windows or other sequences are used.
The output's `metrics.json` reports coverage and the number of padded
windows; CSV rows include the context start and padding count. Training scores
are in-sample, not an independent evaluation.
The `{split}_scores.csv` files retain window scores and window predictions;
`{split}_video_scores.csv` contains the maximum score and prediction per video.
All primary confusion counts and metrics in `metrics.json` are video-level.

The checkpoint stores `model_type`, `history_length`, `history_policy` and
`stride` along with the weights and threshold. Use the same feature scaling,
history policy, spacing and latest-window scoring for inference. Checkpoints
created before `history_policy` was introduced used `complete` histories and
their thresholds must not be used with repeat-padded inputs. Use
`--history-policy complete` to reproduce the earlier strict behavior.

Temporal outputs default to `temporal_autoencoder_video/`, leaving previous
outputs unchanged. The F1 threshold uses validation labels; omit
`--threshold-method f1` for the default ADL 95th-percentile threshold.
Compare models on the same scored windows: repeat-padding and dense evaluation
cover all windows, while complete-history evaluation excludes some windows.
Complete-history evaluation can also omit videos with no complete history;
consult `temporal_coverage` before comparing results.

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

Outputs are saved after each completed trial in `temporal_search_video/`: `results.csv`
contains all trial metrics and `summary.json` identifies the best trial.
Each trial directory contains its training log, model checkpoint, validation
scores, and metrics. The best trial has the highest video-level validation score:

`100 * ((accuracy - 0.9) + (F1 - 0.87)) / 2`

Accuracy and F1 are fractions (0 to 1); the displayed score is a percentage
and can be negative. The offsets are reference values, not minimum requirements.
Ties use lower mean window-level validation ADL reconstruction loss. The
progress output reports each trial's score, F1 and accuracy; `summary.json`
records the best score, while `results.csv` retains the F1 and accuracy needed
to calculate each trial's score. Each trial's threshold is still chosen by
maximizing validation F1, not this selection score. Epochs
are maximums: training can stop early, and
the selected epoch minimizes validation ADL loss. The search stops with an
error if a trial fails and preserves already completed results. Press Ctrl-C
to stop early; finished trials are kept. Reusing an output directory appends new configurations
and keeps all previous trial directories. It skips configurations already tried
and updates the best result only when the score improves (or the score ties and ADL loss is
lower). If untried configurations cannot be found, widen the ranges.
On resumption, existing video-level trials are re-ranked using the score above.
To update the best trial without running any new training, run:

```sh
python search_temporal_autoencoder.py --rerank-only
```

Previously failed trial directories remain untouched and their IDs are skipped.
Only one search may use a directory at a time; a stale `.search.lock` after a
crash must be removed manually after confirming that no search is running.

To keep comparisons meaningful, subsequent runs must use the same seed,
history length and training/validation data. Summaries record a data fingerprint
and the video evaluation rule. Use a different output directory if the data or
preprocessing changes. Old window-level searches, including `temporal_search_v2/`,
cannot be resumed as video-level searches; their rankings and thresholds are
not comparable, and their files remain unchanged.

The search never loads test data. Its best validation F1 is optimistic: both
threshold and hyperparameters are chosen on the same small validation set.
The search uses repeat padding and scores all
windows; `validation_coverage` reports how many needed padding. Earlier results
in `temporal_search/` used complete histories and cannot be compared directly.
Use an independent dataset to assess generalization.

**Important:** Video-level evaluation uses sequence labels, not the provisional
`provisional_depth_frame_index` event labels. It does not establish whether an
alarm occurred during the fall; a high anomaly score can have other causes.
This is not verified clinical fall-detection performance. Check RGB/depth
alignment and validate on independent subjects and data before any safety-critical use.
