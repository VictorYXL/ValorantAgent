"""Fine-tune a shared visual action head with purchase and motion distillation."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import numpy as np
import torch
from torch.nn import functional as F
from agent.va.model_catalog import read_package
from utils.va_protocol import pack_feedback


def examples(manifest, student, teacher):
    for row in json.loads(manifest.read_text(encoding="utf8")):
        path = manifest.parent / (row["name"] + ".npz")
        if path.resolve().parent != manifest.resolve().parent:
            raise ValueError("Expected clips next to the manifest")

        def encode(package):
            return package.encode_group([package.goals[item] for item in row["items"]])

        goal = encode(student)
        target = encode(teacher)
        events = np.array([row["times"][0], *row["clicks"], row["times"][-1]])
        if len(row["clicks"]) != len(row["items"]) or (np.diff(events) <= 0).any():
            raise ValueError("Invalid purchase event times")
        with np.load(path, allow_pickle=False) as clip:
            index = clip["idx"][:, -1]
            images = clip["rgb"]
            stamps = clip["frame_us"]
            times = clip["times"]
            if (
                images.dtype != np.uint8
                or (index < 0).any()
                or (index >= len(images)).any()
                or (np.diff(times) < 0).any()
                or (np.diff(stamps[index]) < 0).any()
            ):
                raise ValueError("Invalid image sequence")
            prev = None
            for time, i in zip(times, index, strict=True):
                stamp = stamps[i]
                if (
                    stamp > time
                    or not events[0] - 200000 <= time <= events[-1] + 300000
                ):
                    continue
                past = (["B"] + ["click"] * len(row["items"]) + ["B"])[
                    : events.searchsorted(stamp)
                ]
                current = images[i]
                yield pack_feedback(
                    past, current if prev is None else prev, current
                ), goal, target
                prev = current


@torch.no_grad()
def targets(manifest, student, teacher, policy, device):
    from itertools import batched

    expert = torch.jit.load(str(teacher.path / "policy.pt"), map_location=device).eval()
    batches = []
    for batch in batched(examples(manifest, student, teacher), 48):
        rgb, ids, query = zip(*batch)
        image = (
            torch.tensor(np.stack(rgb), device=device).permute(0, 3, 1, 2).contiguous()
        )
        encoder = policy.enc
        features = encoder.efficientnet_preprocess((image.bfloat16() / 255).float())
        answers = expert(image[:, None], torch.tensor(query, device=device)).float()
        batches.append(
            (
                encoder.mlp(features.flatten(1)).float(),
                torch.tensor(ids, device=device),
                answers,
            )
        )
    if not batches:
        raise ValueError("No usable examples")
    return tuple(torch.cat(x) for x in zip(*batches))


def contexts(n, device):
    def rand():
        return torch.rand(n, device=device)

    near = (2 * rand() - 1) * math.pi
    far = torch.where(
        rand() < 0.25, (2 * rand() - 1) * math.pi, near + torch.randn_like(near) * 0.85
    )
    last = torch.where(
        rand() < 0.3, (2 * rand() - 1) * math.pi, near + torch.randn_like(near) * 0.45
    )
    yaw = 2 * rand() - 1
    last = (last / (math.pi / 4)).round() * (math.pi / 4) - yaw * 0.09
    history = (
        torch.stack([last.cos(), last.sin(), yaw, torch.ones_like(yaw)], 1)
        * (rand() > 0.24)[:, None]
    )
    return (
        torch.cat(
            [torch.stack([near.cos(), near.sin(), far.cos(), far.sin()], 1), history], 1
        )
        * (rand() > 0.25)[:, None]
    )


def run(args):
    if args.steps < 1 or args.output.exists():
        raise ValueError("Use positive steps and a new output path")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    student = read_package(args.student)
    teacher = read_package(args.teacher)
    if student.protocol != "unified_v1" or teacher.protocol != "waypoints":
        raise ValueError("Expected a unified student and a waypoint teacher")
    device = args.device
    policy = torch.jit.load(str(student.path / "policy.pt"), map_location=device).eval()
    base = policy.head.parent.base
    prior = copy.deepcopy(base)
    for param in base.parameters():
        param.requires_grad_(True)
    with torch.jit.optimized_execution(False):
        features, goals, y = targets(args.manifest, student, teacher, policy, device)
    nav = torch.tensor(
        [
            ids
            for ids, task in zip(student.goals.values(), student.choices)
            if task["task_id"] == "move_to"
        ],
        device=device,
    )
    bits = y[:, [0, 6], :2].reshape(-1, 4)
    opt = torch.optim.AdamW(base.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    n = 128
    # Optimized TorchScript execution caused loss divergence when fitting the loaded head.
    with torch.jit.optimized_execution(False):
        for step in range(args.steps):
            ix = torch.randint(len(features), (n,), device=device)
            x = features[ix]
            pred = base(x, goals[ix], x.new_zeros(n, 8))
            loss = (
                F.binary_cross_entropy_with_logits(pred[:, :4], bits[ix])
                + F.softplus(pred[:, 6:10]).mean()
            )
            loss += (
                5
                * (
                    F.smooth_l1_loss(
                        pred[:, 4:6], y[ix, 0, 2:] / 256, reduction="none", beta=0.04
                    )
                    * bits[ix, 2:3]
                ).mean()
            )
            ctx = contexts(n, device)
            goal = nav[torch.randint(len(nav), (n,), device=device)]
            with torch.no_grad():
                reference = prior(torch.zeros_like(x), goal, ctx)
            motion = base(x, goal, ctx)
            loss += (
                F.mse_loss(motion[:, 6:10].sigmoid(), reference[:, 6:10].sigmoid())
                + 4 * F.mse_loss(motion[:, 10], reference[:, 10])
                + 0.1 * F.softplus(motion[:, :4]).mean()
            )
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    if not any(
        not torch.equal(a, b)
        for a, b in zip(base.parameters(), prior.parameters(), strict=True)
    ):
        raise RuntimeError("No parameters changed")
    out = args.output
    out.mkdir(parents=True)
    for source in student.path.iterdir():
        if source.name not in ("model.json", "policy.pt") and source.suffix in (
            ".pt",
            ".json",
            ".npz",
            ".png",
        ):
            shutil.copyfile(source, out / source.name)
    path = out / "policy.pt"
    policy.save(str(path))
    loaded = torch.jit.load(str(path), map_location=device).eval()
    with torch.no_grad():
        ids = torch.tensor(list(student.goals.values()), device=device)
        image = torch.randint(
            256, (len(ids), 3, 144, 256), device=device, dtype=torch.uint8
        )
        context = torch.randn(len(ids), 44, device=device)
        torch.testing.assert_close(
            loaded(image, ids, context), policy(image, ids, context)
        )
    config = json.loads((student.path / "model.json").read_text(encoding="utf8"))
    config["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "model.json").write_text(
        json.dumps(config, ensure_ascii=False), encoding="utf8"
    )
    read_package(out)
    print(
        f"Exported {out} using {len(features)} examples. Final batch loss {loss.item():.6f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("student", "teacher", "manifest", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=782)
    run(parser.parse_args())
