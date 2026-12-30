# VA interaction teacher

One causal visual policy learns to acquire and release nearby items. Its inputs
are a full RGB frame, a seven-field goal, the previous action and recurrent
state. All commands share the encoder, spatial attention, GRU and readout.
The package uses the existing [VA console](../../../../README.md).

## Inputs

Run the modules below from the repository root in the Linux training
environment. Keep data, checkpoints and packages outside the Git checkout.
Use Python 3.12 and the versions in the project lock file. The reference
recipe uses one CUDA GPU and loads the current phase's banks into memory.

The data root contains these independently versioned assets.

| Path below the data root | Content |
| --- | --- |
| `banks/spike1`, `banks/counter1` | Movement, release, state-only cases and known negative or satisfied goals |
| `banks/weapon2`, `banks/release2` | Acquisition, replacement and release with the recorded item labels |
| `banks/counter3` | Independently labeled already-held items on overlapping video |
| `banks/orb1` | Sustained interactions and result frames |
| `banks/partial` | Interrupted examples for diagnosis only |
| `visual_labels/events` | Independent per-frame outcome annotations |
| `ground/points1` | Rough point annotations on visible targets |

Create each action bank from a reviewed CSV, recording split CSV and the
corresponding timestamp-aligned NPZ clips. Use the same split across all
sources. `dataset.py` defines the source channel order and clip schema.
Each row identifies the source clip, recording, group and fold, interval
`[lo, hi)`, first outcome frame `change`, goal, outcome, review grade,
evidence and independent motion and button masks. Grades A and B are
eligible. State-only examples lack positive action labels. The converter
checks timestamps, writes RGB frames and actions, and records content hashes.

```bash
M=train.va.teachers.interaction
python -B -m "$M.dataset" "$REVIEW" "$CONTEXT" "$DEST" --stage 1 --clips "$CLIPS"
```

Each auxiliary bank has a row-aligned `frames.csv`, raw uint8 `rgb.bin`
and `sha256.txt` for the RGB file. The source recording, group, fold and
minimum stage are mandatory. Outcome labels identify the item, family and
known binary satisfaction state. Families must contain mutually exclusive
outcomes for negative sampling. Point labels include the source frame,
item and pixel coordinates in the 384 by 216 observation. Source annotations
and group IDs are used only during training and offline evaluation.

## Fit and compare

Set `DATA` to the frozen data root and `RUNS` to a new experiment directory.
Phase 1 introduces spike interaction. Phase 2 uses the generic weapon goal.
Phase 3 uses the recorded item names and retains some generic replay. Phase 4
adds sustained interaction. Phases warm-start the same seed and fold and
reset the optimizer. The joint control exposes all banks from phase 1 with
the same update counts, batch sizes, sequence lengths and learning rates.

```bash
M=train.va.teachers.interaction
python -B -m "$M.curriculum" "$DATA" "$RUNS/staged" --seed 51
python -B -m "$M.curriculum" "$DATA" "$RUNS/joint" --seed 51 --joint
```

Use `--end 2` to stop after phase 2. For ablations, `python -B -m "$M.train" --help`
lists the individual options. The optional paired loss contrasts only
overlapping training prefixes with two observed goal labels. Each run
stores its resolved configuration, input and parent hashes, software
versions, training groups and checkpoint diagnostics. Resume with the same
configuration and source. A changed experiment needs a fresh directory.

Training-only ablations share the same observation and action contract.

- `--distill` replays a frozen copy of the immediately preceding checkpoint on
  its original requests. Its cache uses only this fold's eligible training
  frames. Pass `--init` for a parent with the same seed and architecture.
- `--vision-type spatial_contrast` centers each first-layer filter on every
  channel. It supports the same point labels as the spatial encoder.
- `--alternatives` selects the most confusing of several mutually exclusive
  hypotheses for per-frame outcome supervision.
- `--recognition` trains attention in both directions by predicting a point
  for a goal and identifying the goal from its labeled point.
- `--effects` uses confirmed training outcomes to contrast an observed
  interaction against another demonstrated request in the same exclusive
  family. Use only with reliable family labels. No completion label is
  assigned to the alternate request.

For each held-out final phase use the same banks that were used to fit it.

```bash
R="$RUNS/staged/phase4"
B=("$DATA"/banks/{spike1,counter1,weapon2,release2,counter3,orb1})
python -B -m "$M.evaluate" "$R" "${B[@]}"
python -B -m "$M.evaluate" "$R" "${B[@]}" --stage 2 --styles normal freeze --output "$R/coarse.csv"
python -B -m "$M.evaluate" "$R" "${B[@]}" "$DATA/banks/partial" --styles normal --output "$R/probes.csv"
python -B -m "$M.compare" "$R" "${B[@]}" --evidence "$DATA/visual_labels/events"
python -B -m "$M.points" "$R" "$DATA/ground/points1"
python -B -m "$M.report" "$R"
```

Replay feeds model actions back into the model while video stays fixed.
Score the first terminal prediction. Exclude later proposals. `ordered`
requires a single selection before a single release and both before the
labeled change. `weapon` and `generic` require one contiguous interaction
overlapping the demonstration. `channel` also requires temporal IoU of at
least 0.9. Each requires an aligned completion. `paired` compares two goals
on identical frames with independent recurrent histories. The requested
action must occur without an early stop and the already-satisfied control
must finish without pressing keys. Idle metrics also check pointer motion.
Lower counts are better for wrong-first, frozen, stalled and interrupted
completion. Report denominators per seed. Four-fold development scores
guide experiments. Actual outcomes require independent device trials.

## Export and verify

Fit a separate full-development-data checkpoint with `--full`. Held-out
folds are restricted to offline diagnostics. Export only demonstrated goals
and verify the complete package against the eager checkpoint. Use a fresh
destination. Keep the previous stable student intact.

```bash
python -B -m "$M.curriculum" "$DATA" "$RUNS/full" --seed 51 --full
C="$RUNS/full/phase4/fold-1_s51.pt"
python -B -m "$M.export" "$C" "$PACKAGE" "${B[@]}" --device-trial
python -B -m "$M.verify" "$C" "$PACKAGE" "${B[@]}" --device cpu
python -B -m "$M.verify" "$C" "$PACKAGE" "${B[@]}" --device cuda
```

The device-trial flag allows the ordinary console workflow for authorized
single-player testing. Without it a package is offline only. Verification
checks logits, decoded actions, recurrent state, resets and local inference
latency. It never sends input. Use `python -B -m unittest discover -s tests`
for the synthetic CPU suite.
