"""Training-only outcome supervision with incomplete observations.

One user request may already be satisfied in a frame while another is pending.
Labels encode known outcomes, not what to do next. No annotation is an input
to the recurrent network. A family denotes mutually exclusive labels in a
specific source, used only to sample counterexamples.
"""

from collections import Counter, defaultdict

import torch
import torch.nn.functional as F

from utils import trial_goals
from . import SIZE
from .dataset import digest, load_rows, require


def read_evidence(path, sources, device):
    files = {k: digest(path / k) for k in ("frames.csv", "rgb.bin")}
    data = load_rows(path / "frames.csv")
    require(files["rgb.bin"] == (path / "sha256.txt").read_text().strip(), "Invalid image data")
    w, h = SIZE
    n = len(data)
    require(n > 0 and (path / "rgb.bin").stat().st_size == n * h * w * 3, "Bad evidence bank")
    frames = torch.from_file(str(path / "rgb.bin"), size=n * h * w * 3, dtype=torch.uint8)
    split = {}
    for r in [*sources, *data]:
        for k in ("group", "sid"):
            expected = split.setdefault((k, r[k]), int(r["fold"]))
            require(0 <= expected < 4 and expected == int(r["fold"]), "Overlapping label sources")
    for i, r in enumerate(data):
        r["index"] = i
        r["stage"] = int(r["stage"])
        r["fold"] = int(r["fold"])
        r["state"] = int(r["state"])
        require(r["state"] in (0, 1), "Bad outcome")
        r["goal"] = tuple(
            trial_goals.encode({"task_id": r.get("verb", "acquire"), "params": {"item_id": r["item"]}})
        )
    return files, data, frames.view(n, h, w, 3).to(device)


class Examples:
    def __init__(self, data, fold, stage, args):
        self.files, rows, self.frames = data
        device = self.frames.device
        self.rows = [r for r in rows if r["stage"] <= stage and r["fold"] != fold]
        require(self.rows, "No eligible visual labels")
        self.alternatives = args.alternatives
        by_family = defaultdict(set)
        for r in self.rows:
            if r["state"]:
                by_family[r["family"]].add(r["goal"])
        keys = [(r["family"], r["goal"], r["state"]) for r in self.rows]
        freq = Counter(keys)
        counts = Counter(k[0] for k in freq)
        weight = []
        for k in keys:
            weight.append(1 / (freq[k] ** 0.70 * counts[k[0]] ** 0.75))
        self.goals = torch.tensor([r["goal"] for r in self.rows], device=device)
        self.index = torch.tensor([r["index"] for r in self.rows], device=device)
        self.state = torch.tensor([r["state"] for r in self.rows], device=device, dtype=torch.float)
        self.groups = sorted({r["group"] for r in self.rows})
        wrong = [sorted(by_family[k] - {goal}) if value else [] for k, goal, value in keys]
        self.count = torch.tensor(list(map(len, wrong)), device=device)
        maximum = 1 + max(map(len, wrong))
        self.noise = torch.tensor(
            [a + [r["goal"]] * (maximum - len(a)) for a, r in zip(wrong, self.rows)], device=device
        )
        p = torch.tensor(weight, device=device)
        self.sample = torch.multinomial(
            p, (args.steps + args.pretrain) * args.evidence_batch, replacement=True
        ).view(-1, args.evidence_batch)

    def batch(self, step):
        i = self.sample[step]
        count = self.count[i]
        if self.alternatives == 1:
            j = (torch.rand(len(i), device=i.device) * count).long()
            others = self.noise[i, j]
        else:
            # Each row has its own set of mutually exclusive training labels.
            # Rotate the set by a random offset and sample without replacement
            # until the row runs out of eligible alternatives.
            variants = torch.arange(self.alternatives, device=i.device)
            offset = (torch.rand(len(i), device=i.device) * count).long()
            j = (variants[None] + offset[:, None]) % count[:, None].clamp_min(1)
            others = self.noise[i[:, None], j]
        return self.frames[self.index[i]], self.goals[i], others, self.state[i], count > 0


def predict_initial(model, feat, ids):
    b = len(feat)
    out, _ = model.sequence(
        feat[:, None],
        ids,
        feat.new_zeros(b, 1, model.key_count + 2),
        feat.new_zeros(1, b, model.hidden),
    )
    return out[:, 0]


def satisfaction(raw):
    # 'Not yet satisfied' leaves ongoing versus unavailable unspecified.
    return raw[:, -2] - torch.logaddexp(raw[:, -3], raw[:, -1])


def evidence_loss(model, feat, ids, other, status, valid):
    raw = predict_initial(model, feat, ids)
    pos = satisfaction(raw)
    if other.ndim == 3:
        # Use the hardest contradiction from a small subset of known labels.
        # There is no claim about items outside the annotated family.
        k = other.size(1)
        counter = predict_initial(model, feat.repeat_interleave(k, 0), other.flatten(0, 1))
        neg = satisfaction(counter).view(len(feat), k).amax(1)
    else:
        neg = satisfaction(predict_initial(model, feat, other))
    target = F.binary_cross_entropy_with_logits(pos, status)
    foil = F.softplus(neg) + 0.5 * F.softplus(1 + neg - pos)
    return target + (valid * foil).sum() / valid.sum().clamp_min(1)
