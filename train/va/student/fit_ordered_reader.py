"""Train a native-resolution reader while retaining a fitted arrival head.

Use the data layout of fit_visual_arrival. Pass the resulting reader to
export_visual_arrival with --ordered and the original vocabulary.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def samples(folder, supplement):
    lookup, names = json.loads((folder / "vocabulary.json").read_text("utf8"))
    with (folder / "windows.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with np.load(folder / "pixels.npz") as cache:
        images = cache["high"]
    if images.shape != (len(rows), 48, 384) or images.dtype != np.uint8:
        raise ValueError("Expected one 48x384 uint8 strip per window")
    indices, labels = [], []
    for i, row in enumerate(rows):
        positive = row["positive"].lower() == "true"
        if positive or row["negative"].lower() == "true":
            indices.append(i)
            labels.append(row["new" if positive else "old"])
    images = images[indices]
    if supplement:
        with (supplement / "labels.csv").open(encoding="utf8", newline="") as stream:
            extra = [row["name"] for row in csv.DictReader(stream)]
        pixels = np.load(supplement / "high.npy", allow_pickle=False)
        if pixels.shape != (len(extra), 48, 384) or pixels.dtype != np.uint8:
            raise ValueError("Supplement images and labels must match")
        images = np.concatenate([images, pixels])
        labels.extend(extra)
    if not labels:
        raise ValueError("No labeled images")
    return images, [names.index(lookup[key]) for key in labels], len(names)


def augment(x):
    # Sample translated and scaled text strips from the full HUD crop.
    r = torch.rand(len(x), 4, device=x.device)
    scale = 0.77 + 0.38 * r[:, 0]
    affine = x.new_zeros(len(x), 2, 3)
    affine[:, 0, 0] = scale * 160 / 384
    affine[:, 1, 1] = scale * 32 / 48
    affine[:, 0, 2] = (170 - 192 + (r[:, 1] - 0.5) * 32) / 192
    affine[:, 1, 2] = (20 - 24 + (r[:, 2] - 0.5) * 9) / 24
    grid = F.affine_grid(affine, (len(x), 1, 32, 160), align_corners=False)
    u = F.grid_sample(x, grid, align_corners=False, padding_mode="border")
    return (u - F.avg_pool2d(u, 9, 1, 4, count_include_pad=False)) / 40


def train(images, labels, classes, device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(42)
    x = torch.tensor(images, device=device)[:, None].float()
    y = torch.tensor(labels, device=device)
    layers = []
    for src, dst in [(1, 24), (24, 48), (48, 64), (64, 96)]:
        layers.extend([nn.Conv2d(src, dst, 3, padding=1), nn.BatchNorm2d(dst), nn.ReLU()])
        if dst <= 48:
            layers.append(nn.MaxPool2d(2))
    # Four horizontal bins preserve the relative order of glyphs.
    model = nn.Sequential(
        *layers, nn.MaxPool2d((8, 10)), nn.Flatten(), nn.Linear(384, classes)
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(32):
        for i in torch.randperm(len(x), device=device).split(128):
            loss = F.cross_entropy(model(augment(x[i])), y[i])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--supplement", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    model = train(*samples(args.data, args.supplement), args.device)
    with args.output.open("xb") as output:
        torch.jit.save(torch.jit.script(model), output)
