"""Train a shared clockwise bearing regressor on grouped BGR crops."""

import argparse
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F


def validate_groups(m, fold):
    for key in ("sid", "component"):
        if (
            m[[key, "fold"]].isna().any().any()
            or m.groupby(key).fold.nunique().max() != 1
        ):
            raise ValueError(f"Missing or overlapping groups in {key}")
    if fold is not None:
        for name in m.columns:
            if name.startswith("excluded_fold_") and not m[name].eq(fold).fillna(False).all():
                raise ValueError(f"{name} must exclude validation fold {fold} on every row")


def run(args):
    device = args.device
    torch.set_num_threads(1)
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = True
    m = pd.read_csv(args.data / "crop.csv")
    raw = np.load(args.data / "crop.npy", allow_pickle=False)
    if (
        raw.shape != (len(m), 48, 48, 3)
        or raw.dtype != np.uint8
        or not np.isfinite(m.angle).all()
    ):
        raise ValueError("Invalid crops or angles")
    validate_groups(m, args.fold)
    keep = ~m.duplicated(["sid", "time"])
    raw = raw[keep]
    m = m[keep].reset_index(drop=True)
    images = torch.tensor(raw, device=device).permute(0, 3, 1, 2).float() / 255
    angles = torch.tensor(
        m.angle.to_numpy(), device=device, dtype=torch.float32
    ).deg2rad()
    tr = torch.tensor(np.flatnonzero(m.fold != args.fold), device=device)
    val = torch.tensor(np.flatnonzero(m.fold == args.fold), device=device)
    if not len(tr) or (args.fold is not None and not len(val)) or args.steps < 1:
        raise ValueError("Empty split or invalid step count")
    args.output.mkdir(parents=True, exist_ok=False)
    axis = torch.arange(-16, 16, device=device).float()
    y, x = torch.meshgrid(axis, axis, indexing="ij")

    def rand(n):
        return torch.rand(n, 1, 1, device=device)

    def batch(ix, occlusion, *, capture=False):
        n = len(ix)
        delta = rand(n) * 6.283185
        scale = 0.94 + 0.12 * rand(n)
        u = (x + rand(n) * 3 - 1.5) * scale
        v = (y + rand(n) * 3 - 1.5) * scale
        if capture:
            # Keep some crops aligned to the source pixel grid.
            native = rand(n) < 0.25
            delta = torch.where(
                native, (delta / (torch.pi / 2)).round() * (torch.pi / 2), delta
            )
            u = torch.where(native, x + (rand(n) * 2 - 1).round(), u)
            v = torch.where(native, y + (rand(n) * 2 - 1).round(), v)
        a = delta.cos()
        b = delta.sin()
        grid = torch.stack([a * u + b * v + 0.5, a * v - b * u + 0.5], -1) / 24
        patch = F.grid_sample(images[ix], grid, align_corners=False)
        if occlusion:
            phi = rand(n) * 6.283185
            distance = rand(n) * 10 + 7
            mask = (
                (x - distance * phi.cos()) ** 2 + (y - distance * phi.sin()) ** 2
                < (rand(n) * 5 + 3) ** 2
            ) & (rand(n) < 0.7)
            color = torch.rand(n, 3, 1, 1, device=device)
            patch = torch.where(mask[:, None], color, patch)
        if capture:
            strength = torch.rand(n, 1, 1, 1, device=device) * 0.8 - 0.15
            blurred = F.avg_pool2d(patch, 3, 1, 1, count_include_pad=False)
            patch = (patch + strength * (patch - blurred)).clamp(0, 1)
        patch = patch * (0.85 + 0.3 * rand(n)[:, None]) + torch.randn_like(patch) * 0.02
        angle = angles[ix] + delta.flatten()
        return patch, torch.stack([angle.cos(), angle.sin()], 1)

    def model():
        layers = []
        for i, j in [(3, 16), (16, 32), (32, 48)]:
            layers.extend(
                [
                    nn.Conv2d(i, j, 3, padding=1, bias=False),
                    nn.BatchNorm2d(j),
                    nn.SiLU(),
                    nn.MaxPool2d(2),
                ]
            )
        return nn.Sequential(
            *layers, nn.Flatten(), nn.Linear(768, 96), nn.SiLU(), nn.Linear(96, 2)
        ).to(device)

    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=device == "cuda")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    for step in range(args.steps):
        ix = tr[torch.randint(len(tr), (128,), device=device)]
        a, b = batch(ix, True, capture=args.capture_augmentation)
        neg = a[:32].clone()
        neg[:, :, 4:28, 4:28] = torch.rand(32, 3, 1, 1, device=device)
        pred = net(torch.cat([a, neg]))
        z = pred[:128]
        angular = 1 - F.cosine_similarity(z, b)
        if args.loss == "vector":
            positive = (angular.clamp_min(0) + 0.01).sqrt().mean() + (
                z - b
            ).square().mean()
        else:
            positive = angular.mean() + 0.3 * (z.norm(dim=1) - 1).square().mean()
        loss = positive + pred[128:].square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()

    metrics = []
    with torch.no_grad():
        for occ in (False, True):
            if not len(val):
                break
            for world, group in m[m.fold == args.fold].groupby("world"):
                ix = torch.tensor(group.index.to_numpy(), device=device)
                errors = []
                rejects = []
                for _ in range(12):
                    a, b = batch(ix, occ)
                    neg = a.clone()
                    neg[:, :, 4:28, 4:28] = 0
                    pair = torch.cat([a, neg])
                    z = (
                        sum(
                            net(torch.rot90(pair, k, (2, 3))) @ matrix
                            for k, matrix in enumerate(rotations(device))
                        )
                        / 4
                    )
                    pred, empty = z.chunk(2)
                    rejects.append(empty.norm(dim=1) > 0.85)
                    err = F.cosine_similarity(pred, b).clip(-1, 1).acos().rad2deg()
                    errors.append(err[pred.norm(dim=1) > 0.85])
                e = torch.cat(errors)
                metrics.append(
                    dict(
                        world=world,
                        occlusion=occ,
                        count=12 * len(ix),
                        accepted=len(e),
                        median=e.median().item() if len(e) else None,
                        over30=int((e > 30).sum()),
                        false_accept=int(torch.cat(rejects).sum()),
                    )
                )
    path = args.output / "bearing.pt"
    torch.jit.script(net.cpu()).save(str(path))
    check = images[:4, :, 8:40, 8:40].cpu()
    torch.testing.assert_close(net(check), torch.jit.load(str(path))(check))
    report = dict(
        settings=vars(args), training=len(tr), validation=len(val), metrics=metrics
    )
    (args.output / "report.json").write_text(
        json.dumps(report, default=str, indent=2), encoding="utf8"
    )


def rotations(device):
    return torch.tensor(
        [[[1, 0], [0, 1]], [[0, 1], [-1, 0]], [[-1, 0], [0, -1]], [[0, -1], [1, 0]]],
        dtype=torch.float32,
        device=device,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--fold", type=int, help="Validation fold. Omit for full training."
    )
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=257)
    parser.add_argument("--loss", choices=["unit", "vector"], default="unit")
    parser.add_argument(
        "--capture-augmentation",
        action="store_true",
        help="Mix pixel-aligned crops and random sharpness during training only.",
    )
    run(parser.parse_args())
