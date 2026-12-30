"""Freeze reviewed intervals in a portable replay bank. Never feed metadata to the policy."""

import argparse
import csv
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from utils import trial_goals
from . import KEYS, MOUSE_SCALE, SIZE

# Order of keys in the PTS-aligned video/action cache.
SOURCE = (
    "W",
    "A",
    "S",
    "D",
    "one",
    "two",
    "three",
    "four",
    "G",
    "F",
    "Tab",
    "B",
    "Esc",
    "Shift",
    "Space",
    "Ctrl",
    "E",
    "Q",
    "C",
    "X",
    "R",
    "V",
)
CHANNELS = [SOURCE.index(k) for k in KEYS]
N = len(KEYS)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def require(flag, message):
    if not flag:
        raise ValueError(message)


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_clip(pair):
    directory, item = pair
    path = directory / (item + ".npz")
    require(path.resolve().parent == directory.resolve(), "Outside clip directory")
    with np.load(path, allow_pickle=False) as z:
        times = z["pts"]
        valid = z["valid"]
        keys = z["keys"]
        sense = float(z["sensitivity"])
        data = dict(
            times=times,
            valid=valid,
            keys=keys,
            sid=str(z["sid"].item()),
            part=z["part"],
            src=z["idx"],
            delta=z["delta"],
            sensitivity=sense,
            wall=z["wall"],
            offsets=z["offsets"],
            images=z["images"],
        )
    n = len(times)
    require(0 < sense < 100 and np.isfinite(times).all(), "Bad source metadata")
    require(keys.shape == (n - 1, len(SOURCE)) and keys.dtype == np.bool_, "Wrong key layout")
    require(
        np.isfinite(data["delta"]).all() and data["delta"].shape == (n - 1, 2), "Invalid mouse stream"
    )
    return data


def decode_frames(clip, lo, hi):
    frames = []
    off = clip["offsets"]
    for i in range(lo, hi):
        im = cv2.imdecode(clip["images"][off[i] : off[i + 1]], cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError("Invalid JPEG")
        im = cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    return np.stack(frames)


def materialize(pair, root):
    item, rows = pair
    lo = min(r["lo"] for r in rows)
    hi = max(r["hi"] for r in rows)
    clip = load_clip((root, item))
    t = clip["times"]
    require(0 <= lo < hi < len(t), f"Interval outside clip {item}")
    for row in rows:
        a, b = row["lo"], row["hi"]
        require(row["sid"] == clip["sid"], f"Source mismatch {item}")
        span = slice(a, b + 1)
        steps = np.diff(t[span])
        wall = np.diff(clip["wall"][span]) / 1e9
        require(
            clip["valid"][a:b].all()
            and np.all((steps >= 0.02) & (steps < 0.081))
            and np.all(np.abs(steps - wall) < 0.012)
            and np.ptp(clip["part"][span]) == 0,
            f"Recording discontinuity {item}",
        )
        row.update(
            start_s=float(t[a]),
            end_s=float(t[b]),
            change_s=float(t[row["change"]]),
            part=int(clip["part"][a]),
            source_frame=int(clip["src"][a]),
            source_end=int(clip["src"][b]),
        )
    k = clip["keys"][lo:hi]
    delta = np.arcsinh(clip["delta"][lo:hi] * clip["sensitivity"] / MOUSE_SCALE)
    y = np.column_stack((k[:, CHANNELS], delta)).astype(np.float32)
    menu = k[:, 10:13].any(1)
    return (rows, lo, decode_frames(clip, lo, hi), y, menu, t[lo:hi], digest(root / (item + ".npz")))


def read_manifest(csv_path, context, stage):
    items = {}
    for r in load_rows(csv_path):
        if r["grade"] not in ("A", "B"):
            continue
        for field in ("fold", "lo", "hi", "change", "motion", "buttons"):
            r[field] = int(r[field])
        item = r["id"]
        require(re.fullmatch(r"[a-zA-Z0-9_-]+", item), "Malformed clip ID")
        require(0 <= r["fold"] < 4, "Reserved group")
        src = context[r["sid"]]
        require(src["group"] == r["group"] and int(src["fold"]) == r["fold"], "Split mismatch")
        require(r["outcome"] in ("success", "unavailable", "interrupted", "already"), "Unknown outcome")
        require(
            r["lo"] <= r["change"] < r["hi"] and r["hi"] - r["lo"] <= 120,
            f"Invalid change index {item}",
        )
        if r["outcome"] == "already":
            require(
                r["change"] == r["lo"] and not r["buttons"] and not r["motion"],
                "Pre-satisfied examples must start at the boundary without action labels",
            )
        require(r["motion"] in (0, 1) and r["buttons"] in (0, 1), "Invalid loss mask")
        require(r["evidence"].strip(), "Missing evidence")
        require(r["outcome"] != "success" or r["lo"] < r["change"], "Missing approach")
        r["stage"] = stage
        r["goal"] = trial_goals.encode({"task_id": r["verb"], "params": {"item_id": r["item"]}})
        r["digest"] = src["digest"]
        rows = items.setdefault(item, [])
        require(all(r["goal"] != x["goal"] for x in rows), f"Duplicate event/goal {item}")
        rows.append(r)
    require(items, "No reviewed events")
    return items


def build(args):
    cv2.setNumThreads(1)
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    context = {r["sid"]: r for r in load_rows(args.context)}
    items = read_manifest(args.review, context, args.stage)
    roots = [p.resolve() for p in args.clips]

    def read(pair):
        path = [p for p in roots if (p / (pair[0] + ".npz")).exists()]
        require(len(path) == 1, f"Missing or ambiguous clip {pair[0]}")
        return materialize(pair, path[0])

    meta = []
    offset = 0
    with ThreadPoolExecutor(args.jobs) as pool, (folder / "rgb.bin").open("xb") as frames:
        targets, menus, times = [], [], []
        # Bound work in flight, even when the filesystem stalls.
        pairs = list(items.items())
        for i in range(0, len(pairs), 32):
            for rows, lo, x, y, menu, pts, sha in pool.map(read, pairs[i : i + 32]):
                x.tofile(frames)
                targets.append(y)
                menus.append(menu)
                times.append(pts)
                for r in rows:
                    r.update(
                        offset=offset + r["lo"] - lo,
                        length=r["hi"] - r["lo"],
                        boundary=r["change"] - r["lo"],
                        clip_sha256=sha,
                    )
                    meta.append(r)
                offset += len(x)
    np.savez(
        folder / "actions.npz",
        actions=np.concatenate(targets),
        menu=np.concatenate(menus),
        pts=np.concatenate(times),
    )
    manifest = dict(
        version=1,
        shape=[offset, SIZE[1], SIZE[0], 3],
        keys=list(KEYS),
        mouse_scale=MOUSE_SCALE,
        review_sha256=digest(args.review),
        context_sha256=digest(args.context),
        events=meta,
        sha256={k: digest(folder / k) for k in ("rgb.bin", "actions.npz")},
    )
    dump(folder / "manifest.json", manifest)
    print(
        folder,
        len(meta),
        "goals",
        len(items),
        "events",
        offset,
        "frames",
        len({r["group"] for r in meta}),
        "groups",
        digest(folder / "manifest.json"),
    )


def read_banks(paths, check=False):
    import torch

    fingerprint, seen, groups = {}, set(), {}
    rows, rgb, actions, menu, pts = [], [], [], [], []
    shift = 0
    for path in paths:
        manifest = path / "manifest.json"
        info = json.loads(manifest.read_text(encoding="utf-8"))
        require(
            info["version"] == 1 and info["keys"] == list(KEYS) and info["mouse_scale"] == MOUSE_SCALE,
            "Incompatible bank",
        )
        n, h, w, c = info["shape"]
        require((w, h) == SIZE and c == 3 and n > 0, "Bad image dimensions")
        if check:
            for name in ("rgb.bin", "actions.npz"):
                require(digest(path / name) == info["sha256"][name], "Damaged bank")
        require((path / "rgb.bin").stat().st_size == n * h * w * c, "Truncated image bank")
        require(path.name not in fingerprint, "Duplicate bank name")
        fingerprint[path.name] = digest(manifest)
        rgb.append(
            torch.from_file(str(path / "rgb.bin"), size=n * h * w * c, dtype=torch.uint8).view(
                n, h, w, c
            )
        )
        with np.load(path / "actions.npz", allow_pickle=False) as labels:
            actions.append(torch.from_numpy(labels["actions"]))
            menu.append(torch.from_numpy(labels["menu"]))
            pts.append(torch.from_numpy(labels["pts"]))
        require(
            actions[-1].shape == (n, N + 2) and len(pts[-1]) == len(menu[-1]) == n,
            "Inconsistent bank lengths",
        )
        for r in info["events"]:
            for field in ("group", "sid", "digest"):
                require(
                    groups.setdefault((field, r[field]), r["fold"]) == r["fold"],
                    f"Split leak in {r['id']}",
                )
            k = (r["id"], tuple(r["goal"]))
            require(k not in seen, "Repeated demonstration")
            seen.add(k)
            require(
                0 <= r["offset"] <= n - r["length"]
                and 0 <= r["boundary"] < r["length"]
                and r["fold"] in range(4),
                "Invalid episode",
            )
            r["offset"] += shift
            rows.append(r)
        shift += n
    concatenate = lambda tensors: torch.cat(tensors) if len(tensors) > 1 else tensors[0]
    return rows, fingerprint, tuple(concatenate(l) for l in (rgb, actions, menu, pts))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("review", type=Path)
    p.add_argument("context", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--clips", type=Path, nargs="+", required=True)
    p.add_argument("--stage", type=int, required=True)
    p.add_argument("--jobs", type=int, default=5)
    build(p.parse_args())
