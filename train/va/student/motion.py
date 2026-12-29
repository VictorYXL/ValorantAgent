"""Distill route-relative movement and export a new unified model directory.

Run python -m train.va.student.motion BASE OUTPUT --teacher TEACHER
or use --weights STUDENT to export an already trained decoder.
"""

import argparse
import math
import json
import shutil
from pathlib import Path
import torch
from torch import nn
from agent.va.model_catalog import read_package, package_checksums


from train.va.teachers.navigation.motion import Teacher, move


class Motion(nn.Module):
    def __init__(self):
        super().__init__()
        self.r = nn.GRUCell(4, 48)
        self.head = nn.Sequential(
            nn.Linear(56, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 8)
        )

    def forward(self, obs, ctx, h):
        h = self.r(obs, h)
        return self.head(torch.cat([h, ctx], 1)), h


def distill(root, teacher, epochs):
    torch.manual_seed(50)
    torch.set_num_threads(1)
    net = Teacher().cuda()
    net.load_state_dict(torch.load(teacher, weights_only=True))
    net.eval().requires_grad_(False)
    student = Motion().cuda()
    student.r.load_state_dict(net.r.state_dict())
    opt = torch.optim.AdamW(student.parameters(), lr=0.003)
    policy = torch.jit.load(str(root / "policy.pt"), map_location="cuda").eval()
    for par in policy.parameters():
        par.requires_grad_(False)
    ids = json.loads((root / "goals.json").read_text("utf8"))
    goals = torch.tensor(
        [
            ids[g]
            for g in json.loads((root / "navigation.json").read_text("utf8"))["classes"]
        ],
        device="cuda",
    )
    v0 = policy.enc.mlp(
        policy.enc.efficientnet_preprocess(
            torch.zeros(1, 3, 144, 256, device="cuda")
        ).flatten(1)
    ).float()
    n = 2048

    def rand():
        return torch.rand(n, 1, device="cuda")

    def normal():
        return torch.randn(n, 2, device="cuda")

    theta = torch.arange(8, device="cuda") * math.pi / 4
    for epoch in range(epochs):
        h = torch.zeros(n, 48, device="cuda")
        pos = torch.zeros(n, 2, device="cuda")
        radius = 0.7 + rand() * 1.8
        center = torch.cat(
            [radius + rand() * 6 + 0.1, (rand() - 0.5) * radius * 2.5], 1
        )
        slide = rand() < 0.35
        step = 0.75 + rand() * 0.5
        sigma = rand() * 0.65
        delay = (rand() * 3).long()
        alpha = 0.25 + 0.75 * rand()
        old = vel = torch.zeros_like(pos)
        pending = torch.zeros_like(pos)
        noise = normal() * sigma
        inp = pos.repeat(1, 2)
        sh = h.clone()
        hist = inp.clone()
        goal = goals[torch.randint(len(goals), (n,), device="cuda")]
        near = (rand() - 0.5) * math.tau
        losses = []
        for j in range(20):
            out, h = net(inp, h)
            far = near + torch.randn_like(near) * 0.5
            ctx = torch.cat([near.cos(), near.sin(), far.cos(), far.sin(), hist], 1)
            y = policy.head(
                v0.expand(n, -1), goal, ctx, torch.zeros(n, 36, device="cuda")
            )
            w, a, s, d = (y[:, 6:10] > 0).float().unbind(1)
            base = torch.round(torch.atan2(d - a, w - s) * 4 / math.pi).long()
            yaw = y[:, 10:11].clamp(-1, 1) * 0.18
            logits, sh = student(inp, ctx, sh)
            target = (base + out[:, :8].argmax(1)) % 8
            losses.append(nn.functional.cross_entropy(logits, target, reduction="none"))
            idx = torch.where(
                rand().flatten() < min(0.6, epoch / epochs),
                logits.detach().argmax(1),
                target,
            )
            phi = theta[idx, None] + yaw * 0.5 - near
            action = theta[idx, None] - yaw * 0.5
            hist = torch.cat(
                [action.cos(), action.sin(), yaw / 0.18, torch.ones_like(yaw)], 1
            )
            near = near - yaw + torch.randn_like(near) * 0.12
            v = torch.cat([phi.cos(), phi.sin()], 1)
            executed = torch.where(delay == 2, old, torch.where(delay == 1, pending, v))
            old = pending
            vel = vel * (1 - alpha) + executed * alpha
            pending = v
            delta = vel * step
            rel = pos - center
            moved = move(rel, delta, radius, slide)
            pos = pos + moved
            nxt = normal() * sigma
            inp = torch.cat([v, moved + nxt - noise], 1)
            noise = nxt
        loss = torch.stack(losses).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 2)
        opt.step()
        if epoch % 100 == 99:
            print(epoch, float(loss), float(pos[:, 0].mean()), flush=True)
    return student.cpu().eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=700)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--teacher", type=Path)
    source.add_argument("--weights", type=Path)
    args = parser.parse_args()
    root = args.base
    dest = args.output
    if dest.exists() or root.resolve() in dest.resolve().parents or args.epochs < 1:
        parser.error(
            "Use a new output directory outside the base package and positive epochs"
        )
    nav = json.loads((root / "navigation.json").read_text("utf8"))
    if (
        read_package(root).protocol != "unified_v1"
        or nav.get("motion_history") != 4
        or "motion_decoder" in nav
    ):
        parser.error("Expected a unified base with four action history features")
    if args.weights:
        model = Motion().eval()
        model.load_state_dict(
            torch.load(args.weights, map_location="cpu", weights_only=True)
        )
    else:
        model = distill(root, args.teacher, args.epochs)
    script = torch.jit.script(model)
    shutil.copytree(root, dest, ignore=shutil.ignore_patterns("README.txt"))
    script.save(str(dest / "motion.pt"))
    for name, key, value in [
        ("navigation.json", "motion_decoder", "gru_v1"),
        ("model.json", "protocol", "unified_motion_v1"),
    ]:
        path = dest / name
        config = json.loads(path.read_text("utf8"))
        config[key] = value
        path.write_text(json.dumps(config), encoding="utf8")
    read_package(dest)
    print(package_checksums(dest))


if __name__ == "__main__":
    main()
