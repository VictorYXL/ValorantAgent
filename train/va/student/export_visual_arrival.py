"""Export a unified policy with a learned high-resolution arrival head."""

import argparse
import json
from pathlib import Path
import torch
from torch import nn


class VisualArrival(nn.Module):
    def __init__(self, policy, previous, reader, arrival, goals, labels, ordered=False):
        super().__init__()
        self.policy = policy
        self.ordered = ordered
        self.previous = previous
        self.reader = reader
        self.arrival = arrival
        self.register_buffer("goals", torch.tensor(goals))
        self.register_buffer("labels", torch.tensor(labels))

    def forward(self, x, g, c):
        y = self.policy(x, g, c)
        h = torch.cat([c[:, 4:16], c[:, 20:]], 1)
        parent = self.policy.head.parent
        gate = parent.gate(parent.base.emb(g + parent.base.offset).flatten(1)).sigmoid()
        return torch.cat([y[:, :3], y[:, 3:4] + gate * self.previous(h), y[:, 4:]], 1)

    @torch.jit.export
    def navigate_visual(self, x, g, c, mini):
        y = self.policy(x, g, c)
        h = torch.cat([c[:, 4:16], c[:, 20:]], 1)
        parent = self.policy.head.parent
        gate = parent.gate(parent.base.emb(g + parent.base.offset).flatten(1)).sigmoid()
        u = mini[:, :48].amin(-1).unsqueeze(1).float()
        if self.ordered:
            u = u[:, :, 6:38, 99:259]
        else:
            u = nn.functional.interpolate(
                u, size=[24, 192], mode="bilinear", antialias=True
            )
        u = (u - nn.functional.avg_pool2d(u, 9, 1, 4, count_include_pad=False)) / 40
        prob = self.reader(u).softmax(1)
        matches = (g[:, None, :] == self.goals).all(-1)
        index = self.labels[matches.long().argmax(1)].unsqueeze(1)
        target = prob.gather(1, index)
        other = prob.scatter(1, index, 0.0).amax(1, keepdim=True)
        hist = h.reshape(-1, 6, 6)
        base = parent.evidence(
            torch.cat([h, hist.mean(1), hist.std(1, unbiased=False)], 1)
        )
        features = torch.cat([h, target, target - other, base.clamp(-12, 12) / 4], 1)
        done = y[:, 3:4] + gate * (self.arrival(features) - base)
        return torch.cat([y[:, :3], done, y[:, 4:]], 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "policy",
        "previous",
        "reader",
        "arrival",
        "goals",
        "vocabulary",
        "output",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ordered", action="store_true", help="Use the native 32x160 HUD reader")
    args = parser.parse_args()
    lookup, names = json.loads(args.vocabulary.read_text("utf8"))
    goals = json.loads(args.goals.read_text("utf8"))
    navigation = json.loads(args.goals.with_name("navigation.json").read_text("utf8"))
    if set(lookup) != set(navigation["classes"]) or len(set(names)) != len(names):
        raise ValueError("Visual vocabulary does not match the navigation package")
    if len({tuple(goals[k]) for k in lookup}) != len(lookup):
        raise ValueError("Ambiguous navigation goal encoding")
    modules = [
        torch.jit.load(str(path), map_location="cpu").eval()
        for path in (args.policy, args.previous, args.reader, args.arrival)
    ]
    model = VisualArrival(
        *modules, [goals[k] for k in lookup], [names.index(v) for v in lookup.values()], args.ordered
    )
    frozen = torch.jit.freeze(
        torch.jit.script(model.eval()),
        preserved_attrs=["navigate_visual"],
        optimize_numerics=False,
    )
    with args.output.open("xb") as stream:
        torch.jit.save(frozen, stream)


if __name__ == "__main__":
    main()
