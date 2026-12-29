"""Fit a shared arrival correction and export a unified coordinate policy.

Input policy is the unfrozen output of fit_coordinates.py. CSV rows are ordered
by window (sid, post) then zero-based step j. Each window has equal length.
x0..x11 contain the current and previous six ArrivalEvidence features. Empty
features reset history. positive and negative are boolean training labels.
Both false means uncertain. Split recordings before preparing this file.
"""

import argparse
import csv
from pathlib import Path
import torch
from torch import nn


def windows(path, visual=None):
    groups = {}
    with path.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            group = groups.setdefault((row["sid"], row["post"]), [])
            if int(row["j"]) != len(group):
                raise ValueError("Non-contiguous window")
            group.append(row)
    if len(set(map(len, groups.values()))) != 1:
        raise ValueError("Expected equal-length windows")
    features, labels = [], []
    for group in groups.values():
        history = []
        for r in group:
            pair = [float(r[f"x{i}"] or "nan") for i in range(12)]
            valid = bool(torch.isfinite(torch.tensor(pair)).all())
            flags = [r[k].lower() for k in ("positive", "negative")]
            if (
                any(v not in ("true", "false") for v in flags)
                or flags.count("true") > 1
            ):
                raise ValueError("Invalid window labels")
            labels.append([valid and v == "true" for v in flags])
            if not valid:
                history = []
                if visual is None:
                    pair = [0.0] * 12
            features.append(pair + history + [0.0] * (24 - len(history)))
            history = (pair[6:] + history)[:24] if valid else []
    x = torch.tensor(features).reshape(len(groups), -1, 36)
    pos, neg = torch.tensor(labels).reshape(len(groups), -1, 2).unbind(-1)
    keep = pos.any(1) & neg.any(1)
    if not keep.any():
        raise ValueError("No windows containing both arrival and approach")
    if visual is not None:
        if visual.shape != (len(features), 2):
            raise ValueError("Expected two visual scores per row")
        x = torch.cat([x, visual.reshape(len(groups), -1, 2)], -1)
    return x[keep], pos[keep], neg[keep]


def fit(policy, data, penalty, *, contrast=0.0):
    x, positive, negative = data
    direct = x.size(-1) == 38
    h = x[..., :36].flatten(0, 1).contiguous()
    u = h.reshape(-1, 6, 6)
    with torch.no_grad():
        base = policy.head.parent.evidence(
            torch.cat([h, u.mean(1), u.std(1, unbiased=False)], 1)
        ).reshape(x.shape[:2])
    if direct:
        base = base.nan_to_num(nan=-50)
        x = torch.cat([x.nan_to_num(), base.clamp(-12, 12).unsqueeze(-1) / 4], 2)
    if contrast:
        if not direct or not 0 < contrast < float("inf"):
            raise ValueError("Contrast requires visual evidence and a positive weight")
        batch = torch.arange(len(x))
        last_negative = x.size(1) - 1 - negative.long().flip(1).argmax(1)
        before = x[batch, last_negative, 36:38]
    models = []
    for seed in (23, 7, 42, 71, 91):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(x.size(-1), 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
        opt = torch.optim.AdamW(model.parameters(), lr=0.006)
        for _ in range(120):
            delta = model(x).squeeze(-1)
            scores = delta if direct else base + delta
            # Penalize any early trigger and reward at least one valid arrival.
            neg = scores.masked_fill(~negative, -100).amax(1)
            pos = scores.masked_fill(~positive, -100).amax(1)
            regularizer = (
                0.01 * (delta - base.clamp(-6, 6)).square().mean()
                if direct
                else 0.05 * delta.square().mean()
            )
            loss = (
                penalty * nn.functional.softplus(neg) + nn.functional.softplus(-pos)
            ).mean() + regularizer
            if contrast:
                # Hold spatial history fixed and swap only the observed region.
                best = scores.detach().masked_fill(~positive, -100).argmax(1)
                arrived = x[batch, best]
                mismatch = arrived.clone()
                mismatch[:, 36:38] = before
                loss = loss + contrast * (
                    nn.functional.softplus(model(mismatch))
                    + nn.functional.softplus(-model(arrived))
                ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        models.append(model)
    merged = nn.Sequential(nn.Linear(x.size(-1), 80), nn.SiLU(), nn.Linear(80, 1))
    with torch.no_grad():
        for key in ["weight", "bias"]:
            getattr(merged[0], key).copy_(
                torch.cat([getattr(t[0], key) for t in models])
            )
        merged[2].weight.copy_(
            torch.cat([t[2].weight for t in models], 1) / len(models)
        )
        merged[2].bias.copy_(torch.stack([t[2].bias for t in models]).mean(0))
        torch.testing.assert_close(
            merged(x), torch.stack([t(x) for t in models]).mean(0)
        )
    return merged.eval()


class Joint(nn.Module):
    def __init__(self, policy, delta):
        super().__init__()
        self.policy = policy
        self.delta = delta

    def forward(self, x, g, c):
        y = self.policy(x, g, c)
        h = torch.cat([c[:, 4:16], c[:, 20:]], 1)
        parent = self.policy.head.parent
        gate = parent.gate(parent.base.emb(g + parent.base.offset).flatten(1)).sigmoid()
        return torch.cat([y[:, :3], y[:, 3:4] + gate * self.delta(h), y[:, 4:]], 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("policy", "windows", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--penalty", type=float, default=3.0)
    args = parser.parse_args()
    if args.penalty <= 0:
        parser.error("Expected positive penalty")
    torch.set_num_threads(1)
    policy = torch.jit.load(str(args.policy), map_location="cpu").eval()
    delta = fit(policy, windows(args.windows), args.penalty)
    model = torch.jit.script(Joint(policy, delta).eval())
    frozen = torch.jit.freeze(model, optimize_numerics=False)
    with args.output.open("xb") as stream:
        torch.jit.save(frozen, stream)


if __name__ == "__main__":
    main()
