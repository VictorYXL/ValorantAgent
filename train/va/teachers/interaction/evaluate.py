"""Score first terminal decisions and their preceding actions on fixed video."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import KEYS
from .dataset import digest, read_banks, require, N
from .train import load_policy, schedule


def scenarios(rows, style):
    for r in rows:
        n = r["length"]
        boundary = r["boundary"]
        success = r["outcome"] == "success"
        index = np.arange(n)
        if style == "delay":
            if not success:
                continue
            index = np.maximum(np.arange(n + 10) - 10, 0)
            boundary += 10
        elif style == "freeze":
            if not success:
                continue
            index = np.zeros(n, dtype=int)
            boundary = n
        elif style == "stall":
            if not success or boundary < 2:
                continue
            index = np.minimum(index, boundary - 2)
            boundary = n
        elif style == "repeat":
            if not success or n - boundary < 4:
                continue
            index = np.arange(boundary + 2, n)
            boundary = 0
        elif style == "mid":
            if not success or boundary < 6:
                continue
            index = np.arange(boundary // 2, n)
            boundary -= index[0]
        elif style == "reverse":
            if not success:
                continue
            index = index[::-1].copy()
            boundary = 0
        elif style != "normal":
            raise ValueError(style)
        yield r, index, int(boundary)


def metrics(r, style, ix, boundary, raw, truth, pts):
    state = raw[:, -3:].argmax(1)
    n = len(state)
    stop = int(np.flatnonzero(np.r_[state != 0, True])[0])
    status = int(state[stop]) if stop < n else 0
    keys = raw[:, :N] > 0
    active = keys[:stop]
    before = min(stop, boundary)
    y = truth[ix, :N] > 0
    target = y[:boundary]
    matched = status == 1 and stop >= boundary and r["outcome"] == "success"
    early = status == 1 and stop < boundary
    misplaced = np.flatnonzero(active[:, 8])
    order = any(active[:k, 7].any() for k in misplaced)
    select = np.flatnonzero(active[:, 7])
    strict = bool(len(misplaced) and len(select) and select[0] < misplaced[0])
    press = np.flatnonzero(active[:, 9])
    needed = np.flatnonzero(target[:, 9])
    tp = int((active[:before, 9] & target[:before, 9]).sum())
    steps = np.flatnonzero(active[:, :4].any(1))
    post = int((stop > boundary) and active[boundary:].any())
    mouse = np.sinh(raw[:stop, N : N + 2].astype(float))
    human = np.sinh(truth[ix, N : N + 2].astype(float))
    # Agreement on moving frames avoids rewarding idle overlap. Compare
    # directions only up to the earlier of terminal output and labeled change.
    axes = np.array([[0, 1], [-1, 0], [0, -1], [1, 0]])
    predicted = active[:before, :4] @ axes
    expected = target[:before, :4] @ axes
    directed = (predicted * expected).sum(1) > 0
    motion = (expected != 0).any(1)
    pointer = human[:before]
    dot = (mouse[:before] * pointer).sum(1)
    entry = dict(
        id=r["id"],
        group=r["group"],
        sid=r["sid"],
        fold=r["fold"],
        style=style,
        goal="-".join(map(str, r["goal"][:2])),
        variant=r["variant"],
        grade=r["grade"],
        item=r["item"],
        verb=r["verb"],
        outcome=r["outcome"],
        stage=r["stage"],
        motion_label=r["motion"],
        button_label=r["buttons"],
        n=n,
        change=boundary,
        stop=stop,
        done=int(status == 1),
        failed=int(status == 2),
        open=int(status == 0),
        early=int(early),
        aligned=int(matched),
        latency_ms=(round((pts[ix[stop]] - pts[ix[boundary]]) * 1000, 2) if matched else ""),
        move=int(len(steps) > 0),
        step_count=len(steps),
        no_input=int(not active.any() and not np.any(np.rint(mouse * 30))),
        has_key=int(active.any()),
        after=int(post),
        touch=int(active[:, 4:10].any()),
        move_match=int((active[:before, :4] == target[:before, :4]).all(1).sum()),
        human_steps=int(target[:, :4].any(1).sum()),
        compared=before,
        move_directed=int(directed.sum()),
        move_scored=int(motion.sum()),
        pointer_directed=int((dot > 0).sum()),
        pointer_scored=int((pointer != 0).any(1).sum()),
        mouse_l1=float(np.abs(mouse).sum()),
        mouse_error=float(np.abs(mouse[:before] - human[:before]).sum()),
        mouse_zero=float(np.abs(human[:before]).sum()),
        f_steps=len(press),
        f_target=len(needed),
        f_tp=tp,
        f_iou=round(tp / max(len(press) + len(needed) - tp, 1), 4),
        f_longest=int(
            max((len(p) for p in np.split(press, np.flatnonzero(np.diff(press) > 1) + 1)), default=0)
        ),
        f_starts=int(np.diff(np.r_[0, active[:, 9].astype(int)]).clip(0).sum()),
        first_f=int(press[0]) if len(press) else -1,
        expected_f=int(needed[0]) if len(needed) else -1,
        select_main=int(active[:, 4].any()),
        select_side=int(active[:, 5].any()),
        first_g=int(misplaced[0]) if len(misplaced) else -1,
        four_before_g=int(order),
        ordered=int(order and matched),
        first_four=int(select[0]) if len(select) else -1,
        strict=int(strict and matched),
        wrong_first=int(bool(len(misplaced)) and not strict),
        g_starts=int(np.diff(np.r_[0, active[:, 8].astype(int)]).clip(0).sum()),
        four_starts=int(np.diff(np.r_[0, active[:, 7].astype(int)]).clip(0).sum()),
        move_aligned=int(matched and len(steps) and steps[0] < boundary),
        f_aligned=int(matched and len(press) and press[0] < boundary),
        rejected_quiet=int(status == 2 and not active.any()),
        done_quiet=int(status == 1 and not active.any()),
    )
    entry.update(
        ordered_once=int(
            entry["strict"]
            and entry["g_starts"] == entry["four_starts"] == 1
            and entry["first_g"] < boundary
        ),
        release_once=int(
            matched
            and entry["g_starts"] == 1
            and entry["first_g"] < boundary
            and not entry["select_main"]
            and not entry["select_side"]
        ),
        overlap_once=int(matched and entry["f_starts"] == 1 and tp > 0),
        done_idle=int(status == 1 and entry["no_input"]),
        rejected_idle=int(status == 2 and entry["no_input"]),
    )
    for j, name in enumerate(KEYS):
        entry["key_" + name] = int(active[:, j].any())
        entry["label_" + name] = int(target[:, j].any())
    return entry


@torch.inference_mode()
def evaluate(model, rows, arrays, styles, device="cuda"):
    rgb, actions, _, stamps = arrays
    source = np.unique(
        np.concatenate([np.arange(r["offset"], r["offset"] + r["length"]) for r in rows])
    )
    frame_ids = torch.as_tensor(source, device=rgb.device)
    features = torch.cat([model.vision(rgb[i].to(device)) for i in frame_ids.split(256)])
    local = np.full(len(rgb), -1, dtype=np.int64)
    local[source] = np.arange(len(source))
    for style in styles:
        batch = list(scenarios(rows, style))
        if not batch:
            continue
        t = max(len(ix) for _, ix, _ in batch)
        ii = np.stack([np.pad(ix + r["offset"], (0, t - len(ix)), mode="edge") for r, ix, _ in batch])
        require((local[ii] >= 0).all(), "Unknown observation")
        command = torch.tensor([r["goal"] for r, _, _ in batch], device=device)
        feat = features[torch.as_tensor(local[ii], device=device)]
        state = feat.new_zeros(1, len(batch), model.hidden)
        prev = feat.new_zeros(len(batch), 1, N + 2)
        outputs = []
        for k in range(t):
            raw, state = model.sequence(feat[:, k : k + 1], command, prev, state)
            prev = torch.cat([(raw[:, :, :N] > 0).float(), raw[:, :, N : N + 2]], -1)
            outputs.append(raw)
        predictions = torch.cat(outputs, 1).cpu().numpy()
        require(np.isfinite(predictions).all(), "Nonfinite predictions")
        for (r, ix, boundary), prediction in zip(batch, predictions):
            sl = slice(r["offset"], r["offset"] + r["length"])
            yield metrics(
                r, style, ix, boundary, prediction[: len(ix)], actions[sl].numpy(), stamps[sl].numpy()
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("banks", nargs="+", type=Path)
    p.add_argument(
        "--styles", nargs="+", default=["normal", "delay", "freeze", "repeat", "mid", "stall"]
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path)
    p.add_argument("--pattern", default="fold*_s*.pt")
    p.add_argument("--stage", type=int)
    args = p.parse_args()
    rows, banks, arrays = read_banks(args.banks, check=True)
    rgb, *rest = arrays
    arrays = (rgb.to(args.device), *rest)
    result = []
    for path in sorted(args.run.glob(args.pattern)):
        net, cfg = load_policy(path, args.device)
        fold = cfg["fold"]
        require(fold >= 0, "Full-data weights cannot produce held-out scores")
        require(all(banks.get(k) == v for k, v in cfg["banks"].items()), "Replay data mismatch")
        hold = schedule([r for r in rows if r["fold"] == fold], args.stage or cfg["stage"])
        require(
            not set(
                cfg["groups"] + cfg.get("evidence_groups", []) + cfg.get("point_groups", [])
            ).intersection(r["group"] for r in hold),
            "Overlapping groups",
        )
        fingerprint = digest(path)
        if not hold:
            continue
        for item in evaluate(net, hold, arrays, args.styles, args.device):
            result.append(dict(seed=cfg["seed"], checkpoint=fingerprint, **item))
    require(result, "No matching checkpoints or held-out episodes")
    with (args.output or args.run / "replay.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    keys = "aligned early failed open move key_G key_F ordered strict wrong_first f_aligned move_aligned".split()
    totals = defaultdict(list)
    for row in result:
        if row["style"] in ("normal", "freeze", "repeat"):
            totals[row["style"], row["variant"], row["verb"]].append(row)
    print("style variant verb count", *keys)
    for k, b in sorted(totals.items()):
        print(*k, len(b), *[sum(r[x] for r in b) for x in keys])


if __name__ == "__main__":
    main()
