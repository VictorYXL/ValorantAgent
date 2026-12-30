"""Training and diagnostics for spatial cross-attention over the whole image.

A label is a rough point on a visible goal in the current frame. It carries no
claim about visibility outside the annotated frame, intent or action. Learning
does not require any additional inputs at inference.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from utils import trial_goals
from . import SIZE
from .dataset import digest, load_rows, require


def read_points(path, sources, device):
    files = {k: digest(path / k) for k in ("frames.csv", "rgb.bin")}
    require(files["rgb.bin"] == (path / "sha256.txt").read_text().strip(), "Bad image digest")
    data = load_rows(path / "frames.csv")
    w, h = SIZE
    n = len(data)
    count = n * w * h * 3
    require(n > 0 and (path / "rgb.bin").stat().st_size == count, "Bad image bank")
    frames = torch.from_file(str(path / "rgb.bin"), size=count, dtype=torch.uint8)
    split = {}
    for r in [*sources, *data]:
        for key in ("group", "sid"):
            f = split.setdefault((key, r[key]), int(r["fold"]))
            require(0 <= f < 4 and f == int(r["fold"]), "Point split mismatch")
    seen = set()
    for i, r in enumerate(data):
        r["index"] = i
        r["stage"] = int(r["stage"])
        r["fold"] = int(r["fold"])
        r["x"], r["y"] = float(r["x"]), float(r["y"])
        key = r["sid"], r["frame"]
        require(key not in seen, "Multiple labels for a single frame")
        seen.add(key)
        require(0 <= r["x"] < w and 0 <= r["y"] < h, "Bad point")
        item = r["item"]
        r["goal"] = trial_goals.encode(
            {"task_id": r.get("verb", "acquire"), "params": {"item_id": item}}
        )
    return files, data, frames.view(n, h, w, 3).to(device)


def goal(row, stage):
    if row["stage"] == 2 and stage == 2:
        return trial_goals.encode({"task_id": "acquire", "params": {"item_id": "weapon"}})
    return row["goal"]


class PointSampler:
    def __init__(self, data, fold, stage, args):
        self.files, rows, self.frames = data
        device = self.frames.device
        train = [r for r in rows if r["stage"] <= stage and r["fold"] != fold]
        require(train, "No training points")
        freq = Counter((r["stage"], r["source"]) for r in train)
        weights = [freq[r["stage"], r["source"]] ** -0.5 for r in train]
        self.groups = sorted({r["group"] for r in train})
        self.goals = torch.tensor([goal(r, stage) for r in train], device=device)
        self.classes = torch.tensor(sorted({tuple(goal(r, stage)) for r in train}), device=device)
        self.index = torch.tensor([r["index"] for r in train], device=device)
        self.xy = torch.tensor([[r["x"], r["y"]] for r in train], device=device)
        p = torch.tensor(weights, device=device)
        self.sample = torch.multinomial(
            p, (args.steps + args.pretrain) * args.point_batch, replacement=True
        ).view(-1, args.point_batch)
        self.size = torch.tensor(SIZE, device=device, dtype=torch.float)
        self.grid = F.affine_grid(
            torch.eye(2, 3, device=device)[None], (1, 3, SIZE[1], SIZE[0]), align_corners=False
        )

    def batch(self, step):
        i = self.sample[step]
        x = self.frames[self.index[i]]
        xy = (self.xy[i] + 0.5) * 2 / self.size - 1
        # Augment geometry and color equally for all goal categories.
        rand = torch.rand((len(i), 6), device=i.device)
        flip = torch.stack((2 * (rand[:, 0] < 0.5).float() - 1, torch.ones_like(rand[:, 0])), 1)
        scale = (0.88 + rand[:, 1:2] * 0.27) * flip
        center = (xy * scale + 0.4 * (rand[:, 2:4] - 0.5)).clamp(-0.96, 0.96)
        sample_grid = (self.grid - center[:, None, None]) / scale[:, None, None] + xy[:, None, None]
        normalized = x.permute(0, 3, 1, 2).float()
        warped = F.grid_sample(normalized, sample_grid, padding_mode="border", align_corners=False)
        warped = warped * (0.8 + rand[:, 4, None, None, None] * 0.4)
        warped = warped + (rand[:, 5, None, None, None] - 0.5) * 16
        return warped.permute(0, 2, 3, 1).clamp(0.0, 255.0), self.goals[i], center


def point_loss(model, feat, goals, center, classes=None, recognition=0.0):
    raw = model.attention(feat[:, None], model.goal(goals) * model.gain)[:, 0]
    offset = model.position[None, :, :2] - center[:, None]
    # Allow uncertainty in a point picked on an extended object.
    d2 = (offset * offset.new_tensor(SIZE) * 0.5).square().sum(-1)
    density = (-d2 / (2 * 11.0**2)).softmax(1)
    identity = 0.0
    if recognition and classes is not None and len(classes) > 1:
        # A point describes both where something is and which goal it
        # represents. Train the same attention keys in the reverse direction.
        local = feat[:, 128:].reshape(len(feat), 16, -1)
        visual = torch.bmm(local, density.unsqueeze(-1)).squeeze(-1)
        queries = model.query(model.goal(classes) * model.gain)
        matches = (goals[:, None] == classes[None]).all(-1).float()
        identity = F.cross_entropy(visual @ queries.T * 0.25, matches)
    return (
        recognition * identity
        + F.cross_entropy(raw, density)
        + 0.5 * (raw.softmax(1) * offset.square().sum(-1)).sum(1).mean()
    )


@torch.inference_mode()
def evaluate(model, data, cfg, device):
    files, rows, frames = data
    require(model.spatial and cfg["fold"] >= 0, "Expected held-out spatial checkpoint")
    if cfg.get("points"):
        require(cfg["points"] == files, "Changed point bank")
    groups = set(cfg["groups"] + cfg.get("evidence_groups", []) + cfg.get("point_groups", []))
    hold = [r for r in rows if r["stage"] <= cfg["stage"] and r["fold"] == cfg["fold"]]
    require(not groups.intersection(r["group"] for r in hold), "Overlapping groups")
    for start in range(0, len(hold), 128):
        b = hold[start : start + 128]
        x = model.vision(frames[[r["index"] for r in b]].to(device))
        goals = torch.tensor([goal(r, cfg["stage"]) for r in b], device=device)
        h = model.attention(x[:, None], model.goal(goals) * model.gain)[:, 0]
        pos = model.position[:, :2]
        peak = pos[h.argmax(1)]
        soft = h.softmax(1) @ pos
        images = torch.stack((peak, soft), 1)
        coords = ((images + 1) * 0.5 * x.new_tensor(SIZE) - 0.5).tolist()
        for r, (a, b) in zip(b, coords):
            x0, y0 = r["x"], r["y"]

            def distance(v):
                return round(((v[0] - x0) ** 2 + (v[1] - y0) ** 2) ** 0.5, 2)

            yield dict(
                seed=cfg["seed"],
                fold=cfg["fold"],
                id=r["id"],
                k=r["k"],
                group=r["group"],
                stage=r["stage"],
                item=r["item"],
                multiple=r["multiple"],
                source=r["source"],
                actor=r["actor"],
                menu=r["menu"],
                x=x0,
                y=y0,
                peak_x=a[0],
                peak_y=a[1],
                soft_x=b[0],
                soft_y=b[1],
                peak_px=distance(a),
                soft_px=distance(b),
                center_px=distance([191.5, 107.5]),
            )


def main():
    from .train import load_policy

    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("points", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    data = read_points(args.points, [], args.device)
    rows = []
    for path in sorted(args.run.glob("fold*_s*.pt")):
        net, cfg = load_policy(path, args.device)
        rows.extend(evaluate(net, data, cfg, args.device))
    require(rows, "No matching points")
    with (args.run / "point_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for stage in sorted({r["stage"] for r in rows}):
        b = [r for r in rows if r["stage"] == stage]
        print(
            "stage",
            stage,
            len(b),
            {
                k: round(sum(r[k] <= 24 for r in b) / len(b), 4)
                for k in ("peak_px", "soft_px", "center_px")
            },
        )


if __name__ == "__main__":
    main()
