"""Train shared minimap segmentation on synthetic overlays and held-out backgrounds."""

import argparse
from .export_perception import atlas_image
import numpy as np, torch, math
from pathlib import Path
from torch import nn
import torch.nn.functional as F


class Seg(nn.Module):
    def __init__(self):
        super().__init__()

        def layer(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.SiLU()
            )

        self.hi = nn.Sequential(layer(3, 12), layer(12, 12))
        self.mid = nn.Sequential(nn.MaxPool2d(2), layer(12, 24), layer(24, 24))
        self.low = nn.Sequential(
            nn.MaxPool2d(2), layer(24, 32), layer(32, 32), layer(32, 24)
        )
        self.out = nn.Sequential(layer(36, 16), layer(16, 12), nn.Conv2d(12, 1, 1))

    def forward(self, x):
        h = self.hi(x)
        m = self.mid(h)
        y = m + F.interpolate(
            self.low(m), scale_factor=2.0, mode="bilinear", align_corners=False
        )
        return self.out(
            torch.cat(
                [
                    h,
                    F.interpolate(
                        y, scale_factor=2.0, mode="bilinear", align_corners=False
                    ),
                ],
                1,
            )
        )


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.steps < 1:
        raise ValueError("Expected positive step count")
    torch.set_num_threads(1)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = True
    with np.load(args.backgrounds, allow_pickle=False) as data:
        raw = data["bg"]
        folds = data["fold"]
    if (
        raw.dtype != np.uint8
        or raw.ndim != 4
        or raw.shape[-1] != 3
        or folds.shape != (len(raw),)
        or not np.issubdtype(folds.dtype, np.integer)
        or (folds < 0).any()
    ):
        raise ValueError("Invalid backgrounds or fold IDs")
    bg = torch.tensor(raw, device="cuda").permute(0, 3, 1, 2).float() / 255
    train, hold = [
        torch.tensor(np.flatnonzero(sel), device="cuda")
        for sel in (folds != args.fold, folds == args.fold)
    ]
    if not len(train) or not len(hold):
        raise ValueError("Empty training or validation fold")
    images = np.stack([atlas_image(path) for path in args.atlas])
    maps = torch.tensor(images > 80, device="cuda").float()[:, None]
    scale = torch.tensor([images.shape[2], images.shape[1]], device="cuda") / 2
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def batch(pool, n=32, size=96):
        def r(*shape):
            return torch.rand(n, *shape, device="cuda")

        def rand():
            return r(1, 1, 1)

        axis = torch.arange(size, device="cuda") - size / 2
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        angle = r(1, 1) * math.tau
        s = r(1, 1) * 3 + 1.4
        c = angle.cos() * s
        b = angle.sin() * s
        grid = (
            torch.stack([x * c + y * b, -x * b + y * c], -1) / scale
            + r(1, 1, 2) * 1.6
            - 0.8
        )
        # Sample from each reference without making a copy of the full atlas per patch.
        count = min(n, len(maps))
        source = (
            maps
            if count == len(maps)
            else maps[torch.randperm(len(maps), device="cuda")[:count]]
        )
        per_map = math.ceil(n / count)
        if n % count:
            grid = torch.cat([grid, grid[: count * per_map - n]])
        mask = F.grid_sample(
            source, grid.reshape(count, -1, size, 2), align_corners=False
        ).reshape(-1, 1, size, size)
        if n % count:
            mask = mask[torch.randperm(len(mask), device="cuda")[:n]]
        back = bg[pool[torch.randint(len(pool), (n,), device="cuda")], :, :, :]
        back = F.grid_sample(
            back,
            torch.stack([x, y], -1)[None] / size * (0.45 + rand())
            + 0.5 * r(1, 1, 2)
            - 0.25,
            align_corners=False,
        )
        rim = F.max_pool2d(mask, 3, 1, 1) - mask
        alpha = 0.68 + 0.32 * rand()
        gray = 0.38 + 0.19 * rand()
        im = back * (1 - mask * alpha) + mask * alpha * gray
        im = im + rim * (0.3 + 0.6 * rand()) * (1 - im)
        for _ in range(2):
            radius = torch.sqrt(
                (x - rand() * size + size / 2) ** 2
                + (y - rand() * size + size / 2) ** 2
            )
            opacity = (radius < rand() * 12 + 2).float()
            rim = ((radius - (rand() * 10 + 4)).abs() < rand() * 1.5).float()
            im = torch.where(opacity.bool(), r(3, 1, 1), im)
            im = torch.where(rim.bool(), rand(), im)
        for _ in range(2):
            dot = (x - rand() * size + size / 2) ** 2 + (
                y - rand() * size + size / 2
            ) ** 2 < (rand() * 10 + 2) ** 2
            im = torch.where(dot, r(3, 1, 1), im)
        blur = rand() * 0.65
        im = im * (1 - blur) + blur * F.avg_pool2d(im, 3, 1, 1)
        return im + torch.randn_like(im) * 0.015, mask

    net = Seg().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    for i in range(args.steps):
        x, y = batch(train)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(x)
            loss = F.binary_cross_entropy_with_logits(z, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if i % 300 == 299 or i + 1 == args.steps:
            net.eval()
            with torch.no_grad():
                a, b = batch(hold, 64)
                pred = net(a) > 0
                print(
                    i,
                    float(loss.detach()),
                    float((pred & (b > 0.5)).sum() / (pred | (b > 0.5)).sum()),
                    flush=True,
                )
                torch.jit.script(net).save(str(args.output))
            net.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backgrounds", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--atlas", type=Path, nargs="+", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=120)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--deterministic", action="store_true")
    run(parser.parse_args())
