# Shared bearing training

Run from the repository root with Python 3.12, PyTorch, NumPy and pandas.
Use a new output directory for each run.

```sh
python train/va/teachers/navigation/train_bearing.py /path/to/crops /path/to/run0 --fold 0
```

Repeat for each fold. Omit the fold for a full fit after evaluation.
Use `--device cpu --steps 2` for an export smoke test.

Supply aligned files in the input directory.

- `crop.npy` contains uint8 BGR crops with shape (N, 48, 48, 3).
- `crop.csv` contains sid, time, component, fold, world and angle.
  The angle runs clockwise in degrees from up. Keep each recording and
  related component in one fold. The loader keeps the first occurrence
  of each recording timestamp. World is used only for reporting.

The input cache is external. The current labels come from an older arrow
detector. Metrics measure agreement under synthetic transformations and
cannot establish live navigation accuracy. Each held-out crop contributes
12 draws per occlusion condition. False accepts use a black center mask.

The exported TorchScript network accepts float BGR NCHW 32 by 32 in [0,1]
and outputs cosine and sine components. Evaluation averages the vectors
after undoing four quarter turns and accepts norms above 0.85. This
averaging is outside the exported network. The report records the settings,
split sizes and raw counts. Keep experimental weights outside release packages.

## Train from annotated video

Install PyAV and OpenCV in the same environment. Run from the repository
root with an external output path whose parent exists.

```sh
bash scripts/train/bearing.sh RECORDINGS ANNOTATIONS.csv OUTPUT --fold 0
```

The CSV requires sid, component, world, fold, time, x, y and angle.
Each recording lives at RECORDINGS/SID/source/gameplay.mp4. Use unique
video presentation times in seconds to microsecond precision. Coordinates
are integer pixels in the 384 by 384 minimap obtained by resizing the
top-left square of side 43% of frame height. The first 56 rows are masked.
Keep the crop center at least 24 pixels from the boundary. Use nonnegative
fold IDs and exclude reserved recordings before supplying the file.
The command writes crops under OUTPUT/crops and the TorchScript bearing
network and report under OUTPUT/model. This trains only the direction
component. A complete navigation policy also needs player localization,
map registration, planning and control.

After training each fold into RUNS/grouped0, RUNS/grouped1 and so on,
run `python train/va/teachers/navigation/audit_bearing.py DATA RUNS OUTPUT.csv`
from the repository root on the same cache. The bad column indicates
a norm above 0.85 and disagreement above 30 degrees on the original crop.
It does not establish which estimator was correct.

## Relative turns

Run `python evaluate_turns.py frames.csv` in this directory. Supply audit rows
with two extra columns in degrees. Use cumulative calibrated mouse yaw for
`mouse` and the registered map heading for `rot`. Missing registrations stay
empty. The evaluator compares successive observations 50–250 ms apart
within one recording. It reports wrapped errors on common accepted pairs
and separately counts pairs with mouse turns over ten degrees. Mouse data
is offline evaluation evidence only. This metric cannot detect a constant
heading offset or estimate performance outside the input sampling scheme.

## Segmented minimap packages

Run these modules from the repository root. Install OpenCV and use a CUDA
device with BF16 support for segmentation training. Supply same-sized 8-bit
BGRA atlas PNGs in the order of the base package's navigation.json atlases.
Use the original images that generated the base SIFT landmarks. The exporter
checks their order and rejects mismatches.

Prepare backgrounds.npz with bg (uint8 BGR, N x H x W x 3) and fold
(nonnegative integer, N). Keep entire sessions together. Exclude reserved
sessions. The reference run sampled eight background crops per session at
evenly spaced seek points from 10% to 90% of video duration, decoded the
first frame after each keyframe seek, removed the left third and resized
to 512 x 448 with area interpolation. Fold 0 is held out by default.
The reported IoU measures a synthetic batch with held-out backgrounds.

```sh
python -m train.va.teachers.navigation.train_segment backgrounds.npz segment.pt --atlas a.png b.png
for seed in 257 258 259 260; do
  python train/va/teachers/navigation/train_bearing.py crops "run$seed" --seed "$seed" --loss vector
done
python -m train.va.teachers.navigation.export_perception base_package candidate \
  --atlas a.png b.png --segment segment.pt \
  --bearing run257/bearing.pt run258/bearing.pt run259/bearing.pt run260/bearing.pt \
  --threshold 0.7780621
```

Use the vector objective for the segmented package recipe. It combines a
smoothed angular penalty with squared error on the predicted vector. The
default unit objective keeps the original cosine and unit length penalties.
Both train on masked negatives. The trainer's 0.85 diagnostic cutoff applies
to single models. The exported ensemble has its own calibrated cutoff.
The deterministic trainer can produce different weights from historical
experiments that used nondeterministic CUDA kernels.

Use fresh output paths outside the repository. The example threshold belongs
to the evaluated candidate. Calibrate on grouped out-of-fold predictions
when changing training data or architecture. Compare relative turn errors,
rejections, movement interruptions and arrival decisions on held-out traces.
Validate closed-loop performance separately.

For repeatable segmentation runs, set CUBLAS_WORKSPACE_CONFIG=:4096:8 in
the environment before starting Python and pass --deterministic to
train_segment. Keep the seed, input ordering, hardware and software stack
fixed. This option can slow training and raises an error when deterministic
kernels are unavailable. It does not reproduce prior nondeterministic runs.

### Capture augmentation

For the e7 bearing recipe, add `--capture-augmentation` to each vector
training command above. Keep the same four seeds and use fresh run paths.
The trainer samples quarter turns and integer translations for 25% of
training crops to avoid resampling fine detail. It also varies sharpness
with a 3 × 3 local average and a residual weight sampled from −0.15 to 0.65.
Validation and runtime preprocessing stay unchanged. Assess both recorded
video and synchronized live crops because compression can affect confidence.
Reproducing a run requires the same ordered crop data and training settings.

For annotations derived from models trained on this same fold partition,
record each model's held-out fold in a separate CSV column such as
`excluded_fold_center` or `excluded_fold_teacher`. Generate a separate
dataset for each outer validation fold. With `--fold 2`, every declared
column must equal 2 on both training and validation rows. A teacher chosen
by the individual row's fold may have seen the outer validation recordings.
Raw labels need no extra columns. The check relies on declared metadata
and cannot verify the provenance of unmarked inputs.

## Recurrent movement training

Run both stages from the repository root with CUDA PyTorch. Supply a unified
base package with four action history features. Keep all weights outside Git.
The e7 run used the e6 base and a pretrained GRU checkpoint. Omit `--init`
to start from random weights. This changes the training run.

```sh
python -m train.va.teachers.navigation.motion /path/to/teacher.pt --init /path/to/init.pt
python -m train.va.student.motion /path/to/base /path/to/new-package --teacher /path/to/teacher.pt
```

The teacher trains for 450 epochs with randomized contacts, action delays
and position noise. The student trains for 700 epochs against teacher
directions in the base policy's action frame. Use `--epochs 1` on each
command for a smoke test. Use fresh output paths. The resulting package
requires a launcher that supports `unified_motion_v1`.
