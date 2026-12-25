"""Train a shared region reader and fuse out-of-fold scores into arrival decisions.

Run as python -m train.va.student.fit_visual_arrival POLICY DATA OUTPUT.
POLICY is the unfrozen coordinate policy. DATA contains windows.csv (see
fit_arrival, plus component, fold, old and new), pixels.npz (high, uint8
[N,48,384], channel minimum of the minimap top rows in CSV order), and
vocabulary.json (a pair of region-to-name mapping and ordered unique names).
Supply training recordings only. Each source component must occupy one fold.
"""

import argparse
import os
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from .fit_arrival import fit, windows


class GlobalMax(nn.Module):
    def forward(self, x):
        return x.flatten(2).max(2).values


def train_reader(x, y, tr, classes):
    torch.manual_seed(42)
    m = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        GlobalMax(),
        nn.Flatten(),
        nn.Linear(64, classes),
    ).to(x.device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    for epoch in range(24):
        for i in tr[torch.randperm(len(tr))].split(128):
            u = x[i]
            if torch.rand(()) < 0.35:
                r = torch.rand(len(i), 4, device=u.device) - 0.5
                mat = u.new_zeros(len(i), 2, 3)
                mat[:, 0, 0] = 1 + 0.35 * r[:, 0]
                mat[:, 1, 1] = 1 + 0.3 * r[:, 1]
                mat[:, :, 2] = 0.45 * r[:, 2:]
                u = nn.functional.grid_sample(
                    u,
                    nn.functional.affine_grid(mat, u.shape, align_corners=False),
                    align_corners=False,
                    padding_mode="border",
                )
                u = (
                    u * (1.1 + 0.7 * r[:, 0, None, None, None])
                    + torch.randn_like(u) * 0.03
                )
            loss = nn.functional.cross_entropy(m(u), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("policy", "data", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    path = args.data / "windows.csv"
    with path.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup, names = json.loads((args.data / "vocabulary.json").read_text("utf8"))
    fold_by_source = {}
    seen = set()
    previous = None
    for r in rows:
        key = (r["sid"], r["post"])
        if key != previous and key in seen:
            raise ValueError("Window rows must be contiguous for pixel alignment")
        previous = key
        seen.add(key)
        if (
            not r["component"]
            or not r["fold"]
            or fold_by_source.setdefault(r["component"], r["fold"]) != r["fold"]
        ):
            raise ValueError("Invalid source split")
    folds = np.array([r["fold"] for r in rows])
    if len(set(folds)) < 2:
        raise ValueError("At least two folds required")
    data = np.load(args.data / "pixels.npz")["high"]
    if data.shape != (len(rows), 48, 384) or data.dtype != np.uint8:
        raise ValueError("Unexpected pixel cache")
    x = torch.tensor(data, device=args.device)[:, None].float()
    x = nn.functional.interpolate(x, (24, 192), mode="bilinear", antialias=True)
    x = (x - nn.functional.avg_pool2d(x, 9, 1, 4, count_include_pad=False)) / 40
    positive = np.array([r["positive"].lower() == "true" for r in rows])
    valid = positive | np.array([r["negative"].lower() == "true" for r in rows])
    ids = torch.tensor([names.index(lookup[r["new"]]) for r in rows])
    y = torch.tensor(
        [
            names.index(lookup[r["new" if pos else "old"]])
            for r, pos in zip(rows, positive)
        ],
        device=x.device,
    )
    scores = torch.empty(len(x), len(names))
    for fold in sorted(set(folds)):
        tr = torch.tensor(np.flatnonzero(valid & (folds != fold)), device=x.device)
        if not len(tr):
            raise ValueError("No labeled training data in split")
        reader = train_reader(x, y, tr, len(names))
        with torch.no_grad():
            for i in torch.tensor(np.flatnonzero(folds == fold)).split(128):
                scores[i] = reader(x[i]).cpu()
    probs = scores.softmax(1)
    target = probs[torch.arange(len(x)), ids]
    probs[torch.arange(len(x)), ids] = 0
    evidence = torch.stack([target, target - probs.amax(1)], 1)
    policy = torch.jit.load(str(args.policy), map_location="cpu").eval()
    head = fit(policy, windows(path, evidence), 1.5)
    reader = train_reader(
        x, y, torch.tensor(np.flatnonzero(valid), device=x.device), len(names)
    )
    args.output.mkdir(parents=True, exist_ok=False)
    torch.jit.script(reader).save(str(args.output / "reader.pt"))
    torch.jit.script(head).save(str(args.output / "arrival.pt"))


if __name__ == "__main__":
    main()
