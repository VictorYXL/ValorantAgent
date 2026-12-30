"""Behavioral cloning on group-isolated clips with timing and goal supervision."""

import argparse
import copy
import math
import platform
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from utils import trial_goals
from .model import Policy
from .points import PointSampler, point_loss, read_points
from .evidence import Examples, evidence_loss, read_evidence
from .dataset import N, digest, dump, read_banks, require


def synchronize_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")


def schedule(rows, stage):
    """Return immutable goal rows. The training curriculum lives outside the network."""
    result = []
    for r in rows:
        if r["stage"] > stage:
            continue
        if r["stage"] == 2 and stage == 2:
            goal = trial_goals.encode({"task_id": r["verb"], "params": {"item_id": "weapon"}})
            result.append(dict(r, goal=goal))
            continue
        result.append(r)
    return result


def training_rows(rows, fold, stage):
    require(fold in (-1, 0, 1, 2, 3), "Invalid held-out fold")
    train = schedule([r for r in rows if r["fold"] != fold], stage)
    require(train and all(0 <= r["fold"] <= 3 for r in train), "Invalid split")
    for key in ("sid", "group", "digest"):
        held = {r[key] for r in rows if r["fold"] == fold}
        require(not held.intersection(r[key] for r in train), f"Overlap in {key}")
    return train


def load_policy(path, device):
    data = torch.load(path, map_location="cpu", weights_only=True)
    net = Policy(**data["architecture"])
    net.load_state_dict(data["weights"], strict=True)
    return net.to(device).eval(), data


class Sampler:
    def __init__(self, rows, arrays, device, args):
        self.rgb, self.actions, self.menu, self.pts = arrays
        self.batch = args.batch
        self.steps = args.length
        self.device = device
        self.timeline = torch.arange(args.length, device=device)[None]
        self.goals = torch.tensor([r["goal"] for r in rows], device=device)
        self.can_reissue = torch.tensor([[r.get("reissue", "0") == "1"] for r in rows], device=device)
        self.parents = None
        if args.coarse and args.stage >= 3:
            self.parents = torch.tensor(
                [schedule([r], 2)[0]["goal"] if r["stage"] == 2 else r["goal"] for r in rows],
                device=device,
            )
        self.intervals = torch.tensor(
            [
                [
                    r["offset"],
                    r["length"],
                    r["boundary"],
                    int(r["outcome"] not in ("success", "already")),
                ]
                for r in rows
            ],
            device=device,
        )
        # Attribute each class of controls separately. Occlusions are unknown.
        self.masks = torch.tensor(
            [[r["motion"]] * 4 + [r["buttons"]] * 6 + [r["motion"]] * 5 for r in rows],
            dtype=torch.bool,
            device=device,
        )
        groups = [
            (r["stage"], r["verb"], r["outcome"], bool(r["buttons"] or r["motion"])) for r in rows
        ]
        freq = Counter(groups)
        subgroup = Counter((k, r["group"]) for k, r in zip(groups, rows))
        mass = []
        for k, r in zip(groups, rows):
            strength = (1 if k[-1] else 0.28) if k[2] == "success" else args.negative
            if k[2] == "already":
                strength = args.satisfied
            mass.append(
                strength * (1 if r["grade"] == "A" else 0.86) / freq[k] / subgroup[k, r["group"]] ** 0.3
            )
        weights = torch.tensor(mass, device=device)
        self.draw = torch.multinomial(weights, args.steps * args.batch, replacement=True).reshape(
            args.steps, args.batch
        )

        self.foils = {}
        if args.paired:
            # Pair requests only where there is independent evidence for both
            # labels, from this training fold and the same source prefix.
            satisfied = {r["id"]: r for r in rows if r["outcome"] == "already"}
            pairs = []
            for i, r in enumerate(rows):
                other = satisfied.get(r["id"])
                if (
                    other
                    and r["outcome"] == "success"
                    and other["lo"] <= r["lo"]
                    and other["hi"] > r["lo"]
                    and other["goal"] != r["goal"]
                ):
                    require(r["clip_sha256"] == other["clip_sha256"], "Different paired clips")
                    pairs.append((i, other["goal"], min(r["change"], other["hi"]) - r["lo"]))
            if pairs:
                ids, goals, limits = zip(*pairs)
                self.foils = {
                    k: torch.tensor(v, device=device)
                    for k, v in zip(("ids", "goals", "limits"), (ids, goals, limits))
                }
                self.foil_index = torch.randint(
                    len(pairs), (args.steps, args.pair_batch), device=device
                )

    def pair_loss(self, model, step, args):
        j = self.foil_index[step]
        ids = self.foils["ids"][j]
        n = min(args.length, args.pair_length)
        limit = self.foils["limits"][j, None]
        t = self.timeline[:, :n]
        indices = self.intervals[ids, :1] + torch.minimum(t, limit - 1)
        valid = (t < limit) & ~self.menu[indices]
        goals = torch.cat([self.goals[ids], self.foils["goals"][j]])
        with torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            encoded = model.vision(self.rgb[indices.flatten()])
        x = encoded.float().reshape(len(j), n, -1).repeat(2, 1, 1)
        # Identical visuals and zero previous actions prevent using the
        # demonstrator's controls to distinguish these requests.
        raw, _ = model.sequence(
            x, goals, x.new_zeros(len(goals), n, N + 2), x.new_zeros(1, len(goals), model.hidden)
        )
        pending, done = raw.chunk(2)
        a = pending[..., -3] - pending[..., -2]
        b = done[..., -3] - done[..., -2]
        contrast = F.softplus(1.5 + b - a)
        supervised = 0.5 * (F.softplus(-a) + F.softplus(b))
        return masked_mean(contrast + supervised, valid)

    def sample(self, step, args):
        i = self.draw[step]
        t = self.timeline
        base, length, change, failure = self.intervals[i].split(1, -1)
        # Random starts, repeated observations and variable amounts of post-event history.
        rand = torch.rand(5, len(i), 1, device=self.device)
        shift = (rand[0] * (change - 2).clamp_min(0)).long() * (rand[1] < args.shift)
        shift = torch.maximum(shift, (change - self.steps + 4).clamp_min(0))
        lag = (rand[2] * 9).long() * (rand[3] < args.delay)
        index = shift + (t - lag).clamp_min(0)
        if args.stretch:
            scale = 1 - torch.rand_like(rand[0]) * args.stretch
            index = shift + ((t - lag).clamp_min(0) * scale).long()
        prefix = rand[4] < args.freeze
        index = torch.where(prefix, shift, index)
        if args.reissue:
            # Reissuing an already satisfied goal should require no further actions.
            restart = (torch.rand_like(rand[1]) < args.reissue) & failure.eq(0) & change.gt(0)
            if args.verified_reissue:
                restart = restart & self.can_reissue[i]
            tail = change + (torch.rand_like(rand[0]) * (length - change - 2).clamp_min(0)).long()
            index = torch.where(restart, tail + t, index)
        if args.stall:
            # Withhold a random suffix of the visual feedback. The last visible
            # state remains pending. No action targets exist for the missing time.
            stop = shift + (torch.rand_like(rand[0]) * (change - shift - 1).clamp_min(0)).long()
            paused = (torch.rand_like(rand[0]) < args.stall) & (change > shift) & ~prefix
            if args.reissue:
                paused = paused & ~restart
            paused = paused & (index > stop)
            index = torch.where(paused, stop, index)
        else:
            paused = torch.zeros_like(index, dtype=torch.bool)
        known = index.lt(length)
        j = base + torch.minimum(index, length - 1)
        label = (index >= change).long() * (1 + failure)
        if args.grace:
            # Leave noisy boundary frames unscored for state, but keep null action supervision.
            uncertain = (
                (failure == 0) & (change > 0) & (index >= change) & (index < change + args.grace)
            )
        else:
            uncertain = False
        active = (label == 0) & known
        after = known & ~active
        observed = self.actions[j].masked_fill(~active.unsqueeze(-1), 0)
        supervised = (active & ~self.menu[j] & (t >= lag) & ~prefix & ~paused).unsqueeze(-1)
        mask = supervised & self.masks[i, None]
        # Proposals on terminal steps are never applied. Train a configurable
        # proportion of such steps as null controls, keeping status labels intact.
        if args.null_rate:
            null = after
            if args.null_rate < 1:
                null = null & (torch.rand_like(rand[1]) < args.null_rate)
            mask = mask | null.unsqueeze(-1)
        # Blanked history is sampled only for feedback augmentation, never as a missing label.
        h = F.pad(observed[:, :-1], (0, 0, 1, 0))
        # Never copy unrelated player motion or unsupported keys into the policy's history.
        h = h * F.pad(mask[:, :-1], (0, 0, 1, 0))
        hist = h * (torch.rand_like(h[:, :, :1]) > args.history_dropout) * ~prefix.unsqueeze(-1)
        status = known & ~self.menu[j]
        if args.grace:
            status = status & ~uncertain
        goal = self.goals[i]
        if self.parents is not None:
            goal = torch.where(torch.rand_like(rand[2]) < args.coarse, self.parents[i], goal)
        return j, goal, hist, observed, mask, label, status


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1)


def objective(pred, target, mask, label, status, args):
    k = pred[:, :, :N]
    y = target[:, :, :N]
    eligible = mask[:, :, :N]
    # Estimate prevalence over the sampled intervals. No per-task constraints.
    pw = args.gain * ((eligible.sum((0, 1)) + 1) / ((y * eligible).sum((0, 1)) + 1)).sqrt().clamp(1, 6)
    key = masked_mean(
        F.binary_cross_entropy_with_logits(k, y, pos_weight=pw, reduction="none"), eligible
    )
    mouse = masked_mean(
        F.smooth_l1_loss(pred[:, :, N : N + 2], target[:, :, N:], reduction="none"), mask[:, :, N:]
    )
    peak = k.masked_fill(~eligible, -30.0).amax(1)
    present = (y.bool() & eligible).any(1).float()
    event = masked_mean(
        F.binary_cross_entropy_with_logits(peak, present, reduction="none"), eligible.any(1)
    )
    state = pred[:, :, N + 2 :]
    err = F.cross_entropy(state.transpose(1, 2), label, reduction="none")
    # Charge separately for the earliest likely false positive along a trajectory.
    risk = (err * status * label.eq(0)).amax(1).mean()
    ce = masked_mean(err, status)
    if args.balance:
        # Each demonstration contributes separately to active and terminal status.
        pieces = []
        for category in range(3):
            keep = status & label.eq(category)
            avg = (err * keep).sum(1) / keep.sum(1).clamp_min(1)
            pieces.append(masked_mean(avg, keep.any(1)))
        ce = ce + args.balance * (sum(pieces) / 3 - ce)
    # Reward a key event in its demonstrated interval. A peak on an unrelated
    # frame must not compensate for missing the actual interaction.
    hits = y.bool() & eligible
    event_hit = k.masked_fill(~hits, -30.0).amax(1)
    hit = masked_mean(F.softplus(-event_hit), hits.any(1))
    # Early actuation changes the meaning of later commands. Score keys
    # relative to their own demonstrated first press, with one tick of slack.
    before = hits.int().cumsum(1).eq(0) & hits.any(1, keepdim=True) & eligible
    before = before & ~F.pad(hits[:, 1:], (0, 0, 0, 1))
    wrong = k.masked_fill(~before, -30.0).amax(1)
    early = masked_mean(F.softplus(wrong), before.any(1))
    total = (
        args.timing * (hit + early)
        + key
        + args.mouse * mouse
        + args.event * event
        + args.state * (ce + args.risk * risk)
    )
    if args.coverage:
        # Fit a per-event window independently of clip length. Each held control
        # and its complementary frames receive equal total mass.
        def per_clip(x, keep):
            weight = keep.float()
            avg = (x * weight).sum(1) / weight.sum(1).clamp_min(1)
            return masked_mean(avg, keep.any(1))

        keep = hits.any(1, keepdim=True)
        press = per_clip(F.softplus(-k), hits)
        pause = per_clip(F.softplus(k), (~hits) & eligible & keep)
        total = total + args.coverage * (0.5 * press + 0.5 * pause)
    if args.trajectory:
        # Score each observed positive channel and clip separately. Framewise BCE tends
        # to lose short control events when long demonstrations enter the curriculum.
        running = eligible & label.eq(0).unsqueeze(-1)
        current = k.masked_fill(~running, -30.0)
        per_event = masked_mean(F.softplus(args.margin - current.amax(1)), hits.any(1))
        # An onset may shift a few frames with reaction time. Learn a distribution
        # around the observed activation and suppress peaks outside that range.
        support = F.max_pool1d(hits.transpose(1, 2).float(), 5, 1, 2).transpose(1, 2) > 0
        valid_near = support & running
        bad = (~support & eligible) & hits.any(1, keepdim=True)
        outside = k.masked_fill(~bad, -30.0).amax(1)
        inside = k.masked_fill(~valid_near, -30.0).amax(1)
        # False positives can only push down keys that have valid observation labels.
        negative = ~hits.any(1) & eligible.any(1)
        false = masked_mean(F.softplus(peak + 0.5), negative)
        near = masked_mean(F.softplus(args.margin - inside), hits.any(1))
        ranking = masked_mean(F.softplus(1.0 + outside - inside), bad.any(1))
        total = total + args.trajectory * (0.5 * (per_event + near + ranking) + false)
    if args.order:
        # A preceding action can vary in length. Require an activation in
        # its interval and suppress future controls until the first action.
        tick = torch.arange(k.size(1), device=k.device)[None, :, None]
        onset = torch.where(hits, tick, k.size(1)).amin(1, keepdim=True)
        start = onset.amin(-1, keepdim=True)
        prefix = (onset > start) & (onset < k.size(1)) & (tick <= start)
        out_of_order = k.masked_fill(~(prefix & eligible), -30.0).amax(1)
        cross = masked_mean(F.softplus(out_of_order), (prefix & eligible).any(1))
        # Allow input/feedback latency to vary without moving the observed state change.
        neighborhood = F.max_pool1d(hits.transpose(1, 2).float(), 7, 1, 3).transpose(1, 2) > 0
        locally_valid = neighborhood & eligible & label.eq(0).unsqueeze(-1)
        local = k.masked_fill(~locally_valid, -30.0).amax(1)
        near = masked_mean(F.softplus(-local), hits.any(1))
        total = total + args.order * (near + cross)
    if args.segments:
        # Encourage one continuous prediction per demonstrated key hold.
        # Marginalize onset jitter by learning transition counts, including
        # claims that a key was never pressed. No prescribed control sequence.
        valid_pair = eligible & F.pad(eligible[:, :-1], (0, 0, 1, 0), value=True)
        previous = F.pad(hits[:, :-1], (0, 0, 1, 0))
        count = ((hits & ~previous) & valid_pair).sum(1).float()
        activation = torch.sigmoid(2 * k)
        edge = activation - F.pad(activation[:, :-1], (0, 0, 1, 0))
        predicted = (edge.relu() * valid_pair).sum(1)
        missed = F.smooth_l1_loss(predicted, count, reduction="none")
        segment = masked_mean(missed, hits.any(1))
        # Relative onset order among controls, regardless of the actual identities.
        t = torch.arange(k.size(1), device=k.device)[None, :, None]
        first = torch.where(hits, t, k.size(1)).amin(1)
        within = (first[:, :, None] + 1 < first[:, None, :]) & (first[:, None, :] < k.size(1))
        valid = eligible & (t < first[:, None])
        earlier = torch.where(within, first[:, :, None], -1).amax(1)
        blocked = valid & (t <= earlier[:, None])
        penalty = masked_mean(F.softplus(k.masked_fill(~blocked, -30.0).amax(1)), blocked.any(1))
        total = total + args.segments * (segment + 0.25 * penalty)
    if args.coupling:
        # Penalize terminating before completing the demonstrated action interval.
        # A quiet action on valid frames should not be confused with a terminal state.
        any_key = hits.any(2) & status
        margin = torch.logsumexp(state[:, :, 1:], -1) - state[:, :, 0]
        premature = masked_mean(F.softplus(margin + 2.0), any_key)
        total = total + args.coupling * premature
    if args.imitation:
        # Score soft overlap on each annotated action track. An event peak
        # alone cannot distinguish a prolonged press from a brief tap.
        prob = torch.sigmoid(k) * eligible
        overlap = 2.0 * (prob * hits).sum(1) / (prob.sum(1) + hits.sum(1)).clamp_min(1)
        total = total + args.imitation * masked_mean(1.0 - overlap, hits.any(1))
    if args.economy:
        # Weak minimum-effort prior on unobserved controls. These are not
        # relabeled as ground truth and never restrict the output vocabulary.
        pending = status.unsqueeze(2) & label.eq(0).unsqueeze(2)
        excess = masked_mean(F.softplus(k), pending & ~eligible)
        travel = masked_mean(pred[:, :, N : N + 2].abs(), pending & ~mask[:, :, N:])
        total = total + args.economy * (excess + 0.25 * travel)
    return total, torch.stack([key, mouse, event, ce, risk]).detach()


class EffectContrast:
    """Compare requests with mutually exclusive observed effects during training.

    The label describes which request the observed interaction could fulfill.
    Other requests have no terminal label here. They might be achievable via
    an unobserved trajectory. No action is masked during inference.
    """

    def __init__(self, rows, examples, device):
        families = defaultdict(set)
        for row in examples.rows:
            if row["state"]:
                families[row["family"]].add(row["goal"][1])
        # Draw only alternatives demonstrated for the same verb in this split.
        demonstrated = {tuple(r["goal"]) for r in rows if r["outcome"] == "success" and r["buttons"]}
        alternatives = []
        for row in rows:
            key = tuple(row["goal"])
            others = set()
            if row["outcome"] == "success" and row["buttons"]:
                for members in families.values():
                    if key[1] in members:
                        others.update((key[0], item, *key[2:]) for item in members if item != key[1])
            alternatives.append(sorted(others.intersection(demonstrated)))
        maximum = max(map(len, alternatives))
        require(maximum, "No mutually exclusive demonstrated requests")
        self.count = torch.tensor([len(a) for a in alternatives], device=device)
        self.choices = torch.tensor(
            [a + [tuple(row["goal"])] * (maximum - len(a)) for a, row in zip(alternatives, rows)],
            device=device,
        )
        self.goals = torch.tensor([row["goal"] for row in rows], device=device)

    def loss(self, model, sampled, feat, hist, mask, target, label):
        count = self.count[sampled]
        offset = (torch.rand_like(count.float()) * count).long()
        other = self.choices[sampled, offset]
        ids = torch.cat([self.goals[sampled], other])
        blank = hist.new_zeros(2 * len(hist), hist.size(1), hist.size(2))
        scores, _ = model.sequence(
            feat.repeat(2, 1, 1), ids, blank, feat.new_zeros(1, len(ids), model.hidden)
        )
        # Use observed non-motion channels only. The causally relevant
        # control is inferred from the last labeled activation interval.
        requested, alternate = scores[:, :, 4:10].chunk(2)
        eligible = mask[:, :, 4:10] & label.eq(0).unsqueeze(-1)
        hits = eligible & target[:, :, 4:10].bool()
        t = torch.arange(hits.size(1), device=hits.device)[None, :, None]
        last = torch.where(hits, t, -1).amax(1)
        valid = (last == last.amax(1, keepdim=True)) & (last >= 0) & (count[:, None] > 0)
        observed = requested.masked_fill(~hits, -30.0).amax(1)
        wrong = alternate.masked_fill(~eligible, -30.0).amax(1)
        loss = F.softplus(wrong) + 0.5 * F.softplus(1.0 + wrong - observed)
        return masked_mean(loss, valid)


class ReplayTeacher:
    """Distill the previous policy on the same fold's demonstrated requests."""

    @torch.no_grad()
    def __init__(self, policy, info, sampler, rows):
        self.policy = copy.deepcopy(policy).eval().requires_grad_(False)
        device = sampler.device
        # Build a compact lookup from eligible frames. Held-out frames are
        # never encoded, including for auxiliary feature targets.
        allowed = set(map(tuple, info["goals"]))
        requests, frames, eligible = [], [], []
        for r in rows:
            older = schedule([r], info["stage"])
            ids = older[0]["goal"] if older else r["goal"]
            keep = bool(older) and tuple(ids) in allowed
            requests.append(ids)
            eligible.append(keep)
            if keep:
                frames.extend(range(r["offset"], r["offset"] + r["length"]))
        require(frames, "No matching previous goals")
        self.requests = torch.tensor(requests, device=device)
        self.eligible = torch.tensor(eligible, dtype=torch.bool, device=device)
        source = torch.tensor(sorted(set(frames)), device=device)
        self.index = torch.zeros(len(sampler.rgb), device=device, dtype=torch.long)
        self.index[source] = torch.arange(len(source), device=device)
        self.features = torch.cat([self.policy.vision(sampler.rgb[ids]) for ids in source.split(128)])

    def loss(self, model, sampled, index, feat, hist, mask, status):
        # Preserve coarse commands separately from newly introduced IDs.
        ids = self.requests[sampled]
        keep = self.eligible[sampled, None] & status
        state = feat.new_zeros(1, len(ids), model.hidden)
        with torch.no_grad():
            ref, _ = self.policy.sequence(self.features[self.index[index]], ids, hist, state)
        out, _ = model.sequence(feat, ids, hist, state)
        temp = 2.0
        keys = ref[:, :, :N] / temp
        pred = out[:, :, :N] / temp
        target = keys.sigmoid()
        action_kl = F.softplus(pred) - F.softplus(keys) - target * (pred - keys)
        # Soft targets help most around an onset or a release. Silent
        # channels still contribute even when their prevalence is low.
        valid = keep.unsqueeze(-1) & mask[:, :, :N]
        weight = valid.float() * (0.15 + target)
        actions = masked_mean(action_kl, weight)
        pointer = F.smooth_l1_loss(out[:, :, N : N + 2], ref[:, :, N : N + 2], reduction="none")
        motion = masked_mean(pointer, keep.unsqueeze(-1) & mask[:, :, N:])
        state_kl = F.kl_div(
            (out[:, :, -3:] / temp).log_softmax(-1),
            (ref[:, :, -3:] / temp).softmax(-1),
            reduction="none",
        ).sum(-1)
        return temp**2 * (actions + 0.25 * masked_mean(state_kl, keep)) + 0.2 * motion


def fit(rows, arrays, banks, fold, seed, args, path, parent=None, evidence=None, points=None):
    begin = time.monotonic()
    train = training_rows(rows, fold, args.stage)
    device = arrays[0].device
    synchronize_seed(seed)
    arch = dict(
        field_sizes=[len(v) for v in trial_goals.FIELDS.values()],
        key_count=N,
        hidden=args.hidden,
        width=args.width,
        vision_type=args.vision_type,
        visual_scale=args.visual_scale,
        reference=args.reference,
        recurrent_only=args.recurrent_only,
        modulation=args.command_scale,
    )
    if parent:
        model, info = load_policy(parent, device)
        info["architecture"].setdefault("reference", False)
        info["architecture"].setdefault("recurrent_only", False)
        info["architecture"].setdefault("modulation", 1.0)
        require(
            info["fold"] == fold and info["seed"] == seed and info["architecture"] == arch,
            "Incompatible checkpoint",
        )
        prior_groups = set(
            info["groups"] + info.get("evidence_groups", []) + info.get("point_groups", [])
        )
        for source in (rows, evidence[1] if evidence else [], points[1] if points else []):
            require(
                not prior_groups.intersection(r["group"] for r in source if r["fold"] == fold),
                "Parent saw held-out recordings",
            )
        require(
            not info.get("evidence") or evidence and info["evidence"] == evidence[0],
            "Changed visual supervision",
        )
        require(
            not info.get("points") or points and info["points"] == points[0], "Changed point labels"
        )
        require(info["stage"] <= args.stage, "Cannot warm-start from a later stage")
        require(all(banks.get(k) == v for k, v in info["banks"].items()), "Changed replay banks")
        if args.seed_children:
            # Match IDs to their coarser parent in the training curriculum.
            # Use only this fold's training rows to initialize new goal components.
            pairs = {}
            for row in train:
                if row["stage"] > info["stage"]:
                    continue
                before = schedule([row], info["stage"])[0]["goal"]
                for field, (old, new) in enumerate(zip(before, row["goal"])):
                    if new and old and old != new:
                        pairs.setdefault((field, new), set()).add(old)
            with torch.no_grad():
                table = model.tokens.weight
                for (field, new), coarse in sorted(pairs.items()):
                    start = int(model.offset[field])
                    source = table[[start + i for i in sorted(coarse)]].mean(0)
                    table[start + new].lerp_(source, 0.97)
    else:
        model = Policy(**arch).to(device)
    model.train()
    model.encoder.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.012, fused=device.type == "cuda"
    )
    schedule_lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.1)
    baseline = []
    if parent and args.parent_pull:
        baseline = [(param, param.detach().clone()) for param in model.parameters()]
    sampler = Sampler(train, arrays, device, args)
    replay = ReplayTeacher(model, info, sampler, train) if args.distill else None
    examples = Examples(evidence, fold, args.stage, args) if evidence else None
    landmarks = PointSampler(points, fold, args.stage, args) if points else None
    effects = EffectContrast(train, examples, device) if args.effects else None
    history = []
    print("start", path, len(train), "examples", "parent", parent, flush=True)
    for step in range(-args.pretrain, args.steps):
        if examples:
            batch, *truth = examples.batch(step + args.pretrain)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                context = model.vision(batch)
            aux = evidence_loss(model, context.float(), *truth) * args.evidence_weight
        else:
            aux = 0.0
        if landmarks:
            batch, ids, xy = landmarks.batch(step + args.pretrain)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                features = model.vision(batch)
            aux = aux + args.point_weight * point_loss(
                model, features.float(), ids, xy, landmarks.classes, args.recognition
            )
        if step < 0:
            opt.zero_grad(set_to_none=True)
            aux.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            if step % 100 == 0 or step == -1:
                print("pretrain", step, aux.item(), flush=True)
            continue
        index, goal, hist, target, mask, label, status = sampler.sample(step, args)
        if args.compact:
            # Encode each distinct RGB observation once, including when
            # it is repeated for padding or delayed feedback.
            source, gather = index.unique(return_inverse=True)
            x = sampler.rgb[source]
        else:
            x = sampler.rgb[index.flatten()]
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            encoded = model.vision(x)
            if args.compact:
                encoded = encoded[gather]
            else:
                encoded = encoded.reshape(*index.shape, -1)
        feat = F.dropout(encoded[:, :, :128].float(), 0.08, training=True)
        if args.augment:
            # A channel is hidden for the whole episode to avoid temporal flicker.
            feat = feat * F.dropout(torch.ones_like(feat[:, :1]), args.augment, training=True)
        if model.spatial:
            feat = torch.cat((feat, encoded[:, :, 128:].float()), -1)
        state = feat.new_zeros((1, len(index), model.hidden))
        if args.feedback:
            with torch.no_grad():
                teacher, _ = model.sequence(feat.detach(), goal, hist, state)
                keys = (teacher[:, :-1, :N] > 0).float()
                own = F.pad(torch.cat((keys, teacher[:, :-1, N : N + 2]), -1), (0, 0, 1, 0))
                hist = torch.where(torch.rand_like(hist[:, :1, :1]) < args.feedback, own, hist)
        raw, _ = model.sequence(feat, goal, hist, state)
        loss, parts = objective(raw, target, mask, label, status, args)
        if args.cold:
            blank = torch.zeros_like(hist)
            cold, _ = model.sequence(feat, goal, blank, state)
            extra, _ = objective(cold, target, mask, label, status, args)
            loss = (loss + args.cold * extra) / (1 + args.cold)
        if replay:
            loss = loss + args.distill * replay.loss(
                model, sampler.draw[step], index, feat, hist, mask, status
            )
        if effects:
            loss = loss + args.effects * effects.loss(
                model, sampler.draw[step], feat, hist, mask, target, label
            )
        if sampler.foils:
            loss = loss + args.paired * sampler.pair_loss(model, step, args)
        loss = loss + aux
        if baseline:
            loss = loss + args.parent_pull * sum((w - w0).square().mean() for w, w0 in baseline)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        schedule_lr.step()
        if step % 50 == 0 or step == args.steps - 1:
            metrics = [round(v, 5) for v in [loss.item(), *parts.tolist()]]
            require(all(map(math.isfinite, metrics)), "Diverged")
            history.append([step + 1, *metrics])
            print(step + 1, metrics, round(time.monotonic() - begin, 1), flush=True)
    goals = {tuple(r["goal"]) for r in train}
    if sampler.parents is not None:
        goals.update(map(tuple, sampler.parents.tolist()))
    info = dict(
        fold=fold,
        seed=seed,
        stage=args.stage,
        banks=banks,
        architecture=arch,
        parent=digest(parent) if parent else None,
        evidence=examples.files if examples else None,
        evidence_groups=examples.groups if examples else [],
        points=landmarks.files if landmarks else None,
        point_groups=landmarks.groups if landmarks else [],
        groups=sorted({r["group"] for r in train}),
        samples=len(train),
        goals=sorted(goals),
        losses=history,
        elapsed_s=round(time.monotonic() - begin, 2),
    )
    dump(path.with_suffix(".json"), info)
    info["weights"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    torch.save(info, tmp)
    tmp.replace(path)
    print("saved", path, digest(path), flush=True)


def file_name(fold, seed):
    return f"fold{fold}_s{seed}.pt"


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("banks", type=Path, nargs="+")
    p.add_argument("--stage", type=int, required=True, choices=[1, 2, 3, 4])
    p.add_argument("--fold", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--seed", type=int, nargs="+", default=[51, 71, 91])
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=320)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--length", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.00125)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--reissue", type=float, default=0.0)
    p.add_argument("--paired", type=float, default=0.0)
    p.add_argument("--pair-batch", type=int, default=10)
    p.add_argument("--pair-length", type=int, default=12)
    p.add_argument("--shift", type=float, default=0.30)
    p.add_argument("--null-rate", type=float, default=1.0)
    p.add_argument("--coarse", type=float, default=0.0)
    p.add_argument("--coverage", type=float, default=0.0)
    p.add_argument("--trajectory", type=float, default=0.0)
    p.add_argument("--margin", type=float, default=0.8)
    p.add_argument("--timing", type=float, default=0.17)
    p.add_argument("--event", type=float, default=0.48)
    p.add_argument("--mouse", type=float, default=0.18)
    p.add_argument("--state", type=float, default=0.58)
    p.add_argument("--risk", type=float, default=0.20)
    p.add_argument("--satisfied", type=float, default=0.30)
    p.add_argument("--negative", type=float, default=0.35)
    p.add_argument("--delay", type=float, default=0.18)
    p.add_argument("--freeze", type=float, default=0.07)
    p.add_argument("--stall", type=float, default=0.0)
    p.add_argument("--imitation", type=float, default=0.0)
    p.add_argument("--economy", type=float, default=0.0)
    p.add_argument("--compact", action="store_true")
    p.add_argument("--history-dropout", type=float, default=0.50)
    p.add_argument("--recurrent-only", action="store_true")
    p.add_argument("--command-scale", type=float, default=1.0)
    p.add_argument("--verified-reissue", action="store_true")
    p.add_argument("--segments", type=float, default=0.0)
    p.add_argument("--coupling", type=float, default=0.0)
    p.add_argument("--augment", type=float, default=0.0)
    p.add_argument("--reference", action="store_true")
    p.add_argument("--balance", type=float, default=0.0)
    p.add_argument("--distill", type=float, default=0.0)
    p.add_argument("--parent-pull", type=float, default=0.0)
    p.add_argument("--seed-children", action="store_true")
    p.add_argument("--stretch", type=float, default=0.0)
    p.add_argument("--gain", type=float, default=1.0)
    p.add_argument("--order", type=float, default=0.0)
    p.add_argument("--grace", type=int, default=0)
    p.add_argument("--cold", type=float, default=0.0)
    p.add_argument("--feedback", type=float, default=0.0)
    p.add_argument(
        "--vision-type",
        default="coarse",
        choices=["patch", "coarse", "fine", "contrast", "spatial", "spatial_contrast"],
    )
    p.add_argument("--visual-scale", type=float, default=1.0)
    p.add_argument("--points", type=Path)
    p.add_argument("--point-batch", type=int, default=48)
    p.add_argument("--point-weight", type=float, default=0.04)
    p.add_argument("--evidence", type=Path)
    p.add_argument("--evidence-batch", type=int, default=128)
    p.add_argument("--recognition", type=float, default=0.0)
    p.add_argument("--effects", type=float, default=0.0)
    p.add_argument("--alternatives", type=int, default=1)
    p.add_argument("--evidence-weight", type=float, default=0.2)
    p.add_argument("--pretrain", type=int, default=0)
    p.add_argument("--init", type=Path)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    require(not args.effects or args.evidence, "Effect comparisons require labeled families")
    require(not args.recognition or args.points, "Region identification requires point labels")
    require(args.alternatives >= 1, "Positive number of alternative goals required")
    require(
        not args.distill or (args.init and not args.seed_children),
        "Distillation requires an unmodified previous policy",
    )
    require(
        set(args.fold) <= {-1, 0, 1, 2, 3} and (-1 not in args.fold or args.fold == [-1]),
        "Use separate runs for development folds and full-data fitting",
    )
    require(
        min(args.steps, args.length, args.batch, args.pair_batch, args.pair_length) > 0,
        "Batch sizes, lengths and steps must be positive",
    )
    require(args.pretrain >= 0 and args.grace >= 0, "Negative training interval")
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = {k: v if not isinstance(v, Path) else str(v) for k, v in vars(args).items()}
    cfg["banks"] = [str(p) for p in args.banks]
    rows, fingerprints, arrays = read_banks(args.banks, check=True)
    require(max(r["stage"] for r in rows) <= args.stage, "Unexpected future stage")
    require(args.evidence or args.points or not args.pretrain, "Pretraining needs extra labels")
    require(
        not args.points or args.vision_type in ("spatial", "spatial_contrast"),
        "Points need spatial attention",
    )
    points = read_points(args.points, rows, args.device) if args.points else None
    cfg["point_files"] = points[0] if points else None
    evidence = (
        read_evidence(args.evidence, rows + (points[1] if points else []), args.device)
        if args.evidence
        else None
    )
    cfg["evidence_files"] = evidence[0] if evidence else None
    cfg.update(
        bank_digests=fingerprints,
        torch=str(torch.__version__),
        python=platform.python_version(),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name() if args.device == "cuda" else "",
        source={
            p.name: digest(p)
            for p in Path(__file__).parent.glob("*.py")
            if p.name
            in ("train.py", "model.py", "dataset.py", "evidence.py", "points.py", "__init__.py")
        },
    )
    cfg["goal_fields"] = trial_goals.FIELDS
    cfg["parents"] = (
        {file_name(f, s): digest(args.init / file_name(f, s)) for f in args.fold for s in args.seed}
        if args.init
        else {}
    )
    config_path = args.output / "config.json"
    if config_path.exists():
        import json

        require(
            json.loads(config_path.read_text(encoding="utf-8")) == cfg, "Use a new output directory"
        )
    else:
        dump(config_path, cfg)
    arrays = tuple(x.to(args.device) for x in arrays)
    for seed in args.seed:
        for fold in args.fold:
            name = file_name(fold, seed)
            path = args.output / name
            if not path.exists():
                parent = args.init / name if args.init else None
                fit(rows, arrays, fingerprints, fold, seed, args, path, parent, evidence, points)


if __name__ == "__main__":
    main()
