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
