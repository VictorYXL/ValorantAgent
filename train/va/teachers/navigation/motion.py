"""Train the recurrent teacher on randomized obstacles, delays and noisy positions."""

import argparse
import math
from pathlib import Path
import torch
from torch import nn


def move(rel, delta, radius, slide):
    length = delta.norm(dim=1, keepdim=True).clamp_min(1e-6)
    proj = -(delta * rel).sum(1, True) / length.square()
    gap = (rel + delta * proj.clamp(0, 1)).norm(dim=1, keepdim=True)
    contact = proj - (
        (radius.square() - (rel + proj * delta).square().sum(1, True))
        .clamp_min(0)
        .sqrt()
        / length
    )
    fraction = torch.where((gap < radius) & (proj > 0), contact.clamp(0, 1), 1.0)
    norm = (rel + fraction * delta) / radius
    tangent = delta - norm * (delta * norm).sum(1, True)
    moved = delta * fraction + torch.where(
        slide & (fraction < 1), tangent * (1 - fraction), 0.0
    )
    return moved


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.r = nn.GRUCell(4, 48)
        self.head = nn.Linear(48, 9)

    def forward(self, x, h):
        h = self.r(x, h)
        return self.head(h), h


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--init", type=Path, help="Optional pretrained teacher checkpoint"
    )
    parser.add_argument("--epochs", type=int, default=450)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("Use a new output file and positive epochs")
    torch.manual_seed(50)
    torch.set_num_threads(1)
    net = Teacher().cuda()
    if args.init:
        net.load_state_dict(
            torch.load(args.init, map_location="cpu", weights_only=True)
        )
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    n = 1024

    def rand():
        return torch.rand(n, 1, device="cuda")

    def normal():
        return torch.randn(n, 2, device="cuda")

    theta = torch.arange(8, device="cuda") * math.pi / 4

    for epoch in range(args.epochs):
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
        samples = []
        for j in range(40):
            out, h = net(inp, h)
            logp = out[:, :8].log_softmax(1)
            prob = logp.exp()
            idx = (logp.detach() - torch.empty_like(logp).exponential_().log()).argmax(
                1
            )
            phi = (rand() - 0.5) * 0.74 + theta[idx, None]
            v = torch.cat([phi.cos(), phi.sin()], 1)
            executed = torch.where(delay == 2, old, torch.where(delay == 1, pending, v))
            old = pending
            vel = vel * (1 - alpha) + executed * alpha
            delta = vel * step
            pending = v
            rel = pos - center
            moved = move(rel, delta, radius, slide)
            pos = pos + moved
            reward = (
                moved[:, 0]
                - 0.04 * pos[:, 1].abs()
                - 0.08 * (v - inp[:, :2]).square().sum(1)
            )
            nxt = normal() * sigma
            inp = torch.cat([v, moved + nxt - noise], 1)
            noise = nxt
            samples.append(
                (
                    reward,
                    out[:, 8],
                    logp.gather(1, idx[:, None])[:, 0],
                    -(prob * logp).sum(1),
                )
            )
        ret = 0
        loss = 0
        for reward, value, lp, entropy in reversed(samples):
            ret = reward + 0.88 * ret
            adv = ret - value
            loss = (
                loss
                + (-lp * adv.detach() + 0.25 * adv.square() - 0.025 * entropy).mean()
            )
        opt.zero_grad()
        (loss / 40).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        if epoch % 50 == 49:
            print(epoch, pos[:, 0].mean().item(), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(net.state_dict(), stream)


if __name__ == "__main__":
    main()
