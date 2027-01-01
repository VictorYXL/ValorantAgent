# Valorant Agent

Valorant Agent trains visual policies and runs the local Valorant Agent Console for authorized
single-player testing. Keep recordings, annotations, checkpoints and output
packages outside this checkout.

| Directory | Contents |
| --- | --- |
| `train/` | Navigation, unified student fine-tuning and [interaction teacher experiments](train/va/teachers/interaction/README.md) |
| `agent/` | VA package loading, inference, capture, recording and Pico execution |
| `scripts/` | Valorant Agent Console, task editor and launchers |
| `utils/` | Shared goal vocabulary, validation and action formats |

## Valorant Agent Console on Windows

Use Python 3.12. Put each complete, trusted model package under
`../models/va/<version>/` relative to the repository. Keep the package files
together, including the policy, goals, manifest and navigation assets.
The console lists stable releases first and sorts experiment numbers numerically.
Choose an experimental package explicitly. After a version consolidation,
sync the complete model and task list directories before restarting the console.
Check the package SHA256 against the [model index](../models/va/README.md).
An older experiment can share a name or a policy file with a different package.

Run `scripts\agent\start.cmd` from the checkout. The launcher uses the
interpreter in `VA_PYTHON` if set, then the repository's `.venv`, then
`uv run --locked` or Python on PATH. For an NVIDIA system with a CUDA 13.0
compatible driver, run these commands from the repository in PowerShell.
Use the same two installation commands when refreshing this environment
to keep the CUDA build of PyTorch.

```powershell
uv sync --locked --python 3.12 --no-install-package torch --inexact
uv pip install --python .venv\Scripts\python.exe "torch==2.14.1+cu130" --index-url https://download.pytorch.org/whl/cu130
$env:VA_PICO_PORT = "COM4"
.\scripts\agent\start.cmd
```

Set `VA_MODEL_DIR` to override the directory containing the packages.
Use a compatible CUDA build of PyTorch for GPU inference. The console
opens at http://127.0.0.1:8765. Select a model, edit or import the task
queue and load the model. The web queue supplies the high-level commands.
Local and remote VLM providers are not included.

Optional JSON task lists live in `../data/va_task_lists/` outside Git.
The console displays Chinese task names, parameter labels and queue titles.
Saved lists use stable task IDs and English item aliases where defined.
Older lists with canonical item names remain valid.
Set `VA_TASK_LIST_DIR` to use a different directory. The console can also
create queues manually and import or export `test_va.queue.v1` files.
An empty or missing directory leaves manual entry available. Synchronize
the model root (including `goal_methods.json`) and the task list directory
together. The local interaction presets cover spike pickup (04.1),
walk-over pickup (04.2), orb collection (04.3) and interaction pickup
(04.4). Select a teacher that supports the desired command.

Connect a Pico with the matching GameSkill firmware before execution.
The serial transport and frame encoder are included. Check the active
game window and stop controls before sending input.

- F8 executes the next task while the game is focused.
- F9 skips the current task.
- F12 ends the session early or retries a failed save.

Completing or skipping the final queue entry automatically ends the session.
The console waits for input release and task logging, stops recording, unloads
the model and clears the queue. Save the queue beforehand to reuse it. Other
entries still wait for F8. A timeout, loss of focus or execution error keeps
the current entry available for retry or F9.

The default recording directory is `../others/experiments/va/<version>/`.
On Linux, run `python scripts/agent/observer.py` to inspect the console and
load models without Windows hotkeys, capture or device execution.
Set `VA_NO_BROWSER=1` for headless use.

### Recurrent trial packages

Select the trial model explicitly. The console keeps existing packages first.
Use the usual F8 workflow for a device-enabled package in an authorized
single-player trial. Verify the game window, Pico, sensitivity and stop controls.
F9 skips and F12 stops as usual. Model-reported failure keeps the current task
in the queue.

New interaction teacher packages default to **1.0**. With the in-game aim
sensitivity set to **1.0**, launch `scripts\agent\start.cmd` directly.
The console uses `sensitivity` from the package's `model.json`. A mismatch
changes the physical turn angle. Check `tasks[].sensitivity` in `result.json`
to confirm the value used during a trial.

Earlier packages such as `v0.5_e6` still specify `0.3`. To run one at 1.0,
close the console and launch it from the repository in PowerShell.

```powershell
$env:VA_MOUSE_SENSITIVITY = "1.0"
.\scripts\agent\start.cmd
```

This override applies to programs started from that PowerShell session.
If your in-game aim sensitivity differs, use its actual positive value.

Recurrent packages exported for diagnosis (`shadow_only` true or omitted)
can only run in offline replay. A legacy `VA_SHADOW=1` setting also blocks
the live runner. With recording enabled, `result.json` names each RGB trace.
Check the predictions in `plans`, actions in `events`, and `termination`
against the recording.

Each package has a TorchScript `policy.pt`, a `goals.json` object mapping
names to supported seven-integer vectors and a `model.json` manifest.
Use the lowercase SHA256 digest of the policy for `sha256`.
The following settings illustrate the manifest fields.

```json
{
  "protocol": "recurrent_v1",
  "goal_version": "goal_v1_trial",
  "sha256": "<64 lowercase hex characters>",
  "keys": ["W", "A", "S", "D", "one", "two", "three", "four", "G", "F", "Shift", "Space", "Ctrl"],
  "frame_size": [384, 216],
  "step_ms": 50,
  "hidden_size": 128,
  "sensitivity": 1.0,
  "mouse_scale": 9.0,
  "shadow_only": false
}
```

`utils/trial_goals.py` keeps the existing vocabulary IDs and appends
`acquire` (9), `release` (10), `spike` (153), `orb` (154) and `weapon` (155).
An individual trial goal uses the verb and item followed by five zeros.
For example, `[9,153,0,0,0,0,0]` selects `acquire` with `item_id=spike`.
Only listed goals are selectable.

For `acquire` with `item_id=weapon`, queues may also specify
`params.method`. Use `walk_over` for automatic pickup or `interact` to
approach and use the interaction control, allowing a replacement.
The console checks this request against `goal_methods.json` in the model
root, keyed by the complete package SHA-256. It never switches models.
A missing declaration permits only legacy requests. An omitted method
retains the selected teacher's behavior. The queue and recording include
the resolved method when known and mark its source as `command` or
`package`. Saved queues carry the resolved choice.

Both frozen teachers still receive `[9,155,0,0,0,0,0]`. Preserve the
method separately when grouping examples for joint training. The helper
`utils.goal_methods.training_key` rejects ambiguous weapon commands.

For K keys and D hidden units, `forward(rgb, goal, previous, state)` takes
uint8 RGB `[1,H,W,3]`, int64 goal `[1,7]`, float32 previous action
`[1,K+2]` and float32 state `[1,1,D]`. It returns float32 logits and
mouse values `[1,K+5]` and the next float32 state `[1,1,D]`. Positive
key logits hold the corresponding controls. The next two values encode
`asinh(mouse_counts * sensitivity / mouse_scale)`. The final three logits
choose controls, done or failed by argmax. Terminal steps send no controls.
Previous action contains binary key decisions and the two encoded mouse
values before rounding. History starts at zero for each task.

The Linux workspace keeps the synthetic policy, mock device and recording
tests under `../others/temp/tests/va`. From the repository root run
`python -B -m unittest discover -s ../others/temp/tests/va -v`.

## Linux training

From the repository root run `uv sync --locked --python 3.12 --extra train`
and activate the environment with `source .venv/bin/activate`. Use new
output paths for each run. Keep held-out recordings and related sessions
out of training inputs.

### Bearing network

```sh
bash scripts/train/bearing.sh RECORDINGS ANNOTATIONS.csv OUTPUT --fold 0
```

See the [annotation schema and evaluation commands](train/va/teachers/navigation/README.md).
The result is a component checkpoint. Existing VA packages do not
automatically load this experimental checkpoint.

### Unified student

The following command fine-tunes a compatible v0.4_e1 student with a v0.1
purchase teacher. It retains a frozen copy of the initial motion head for
distillation on sampled directions and action histories. It reuses the
student encoder, arrival model and spatial assets.

```sh
python -m train.va.student.fit ../models/va/v0.4_e1 ../models/va/v0.1 \
  ../data/purchases/train.json ../others/student-candidate --steps 1000
```

Supply an explicit training-only JSON array of purchase annotations. Each
record needs a clip basename, ordered package item names, event times and
one click per item. All times are integer microseconds in the video timebase.
The first and last entries of `times` mark opening and closing the shop.

```json
[{"name":"clip01","items":["幻影"],"times":[1000000,1200000,1500000],"clicks":[1200000]}]
```

Place each matching `<name>.npz` next to the manifest. Include RGB uint8
frames `rgb[N,H,W,3]`, presentation timestamps `frame_us[N]`, observation
timestamps `times[M]` and integer frame indices `idx[M,K]`. The last column
selects the current frame. Observations using future frames are skipped.
The trainer queries the teacher with encoded purchase histories. These
predictions are supervision, not evidence that a transaction completed.

The output includes the updated TorchScript policy, model checksum and
inherited assets. Evaluate on separate recordings before deployment.
This is a fine-tuning workflow. Rebuilding all historical teachers and
assets from scratch is outside its scope.

### Merge compatible action heads

Use this optional export step when two unified students share their encoder,
goal vocabulary, embeddings and all policy weights outside the action MLP.
For example, transfer the two pointer coordinate outputs from a student
trained with the shared layers frozen.

```sh
python -m train.va.student.merge ../models/va/v0.4_e2 ../others/head-only-student \
  ../others/merged-student --rows 4 5
```

Rows are zero-based. The first package supplies the other outputs and all
navigation assets. The exporter combines both MLPs into one wider network
and checks its outputs after serialization. The exporter removes unused
units and combines identical affine units. Distinct new weights can still
increase the hidden width.
The standard fine-tuning command above can also change shared layers, so
its output may fail the compatibility checks. Validate the merged package
on separate recordings before deployment.
