"""Exact same-prefix counterfactual replays and visual outcome checks."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .dataset import N, digest, read_banks, require
from .evidence import predict_initial, read_evidence, satisfaction
from .train import load_policy, schedule


def pairs(rows, stamps):
    by_clip = defaultdict(list)
    for row in rows:
        by_clip[row["id"]].append(row)
    for bundle in by_clip.values():
        for pos in bundle:
            if pos["outcome"] != "success" or not pos["buttons"]:
                continue
            for alt in bundle:
                if alt["outcome"] not in ("already", "unavailable") or alt["goal"] == pos["goal"]:
                    continue
                begin = max(pos["lo"], alt["lo"])
                end = min(pos["change"], alt["hi"])
                if end - begin < 2:
                    continue
                p = pos["offset"] + begin - pos["lo"]
                q = alt["offset"] + begin - alt["lo"]
                n = end - begin
                require(
                    pos["clip_sha256"] == alt["clip_sha256"]
                    and torch.equal(stamps[p : p + n], stamps[q : q + n]),
                    "Unequal source prefix",
                )
                yield pos, alt, p, n


def trajectory(model, features, command):
    state = features.new_zeros(1, len(command), model.hidden)
    prev = features.new_zeros(len(command), 1, N + 2)
    out = []
    for t in range(features.size(1)):
        raw, state = model.sequence(features[:, t : t + 1], command, prev, state)
        prev = torch.cat(((raw[:, :, :N] > 0).float(), raw[:, :, N : N + 2]), -1)
        out.append(raw)
    y = torch.cat(out, 1)
    require(torch.isfinite(y).all().item(), "Nonfinite predictions")
    return y


@torch.inference_mode()
def paired(model, rows, arrays, device):
    rgb, actions, _, pts = arrays
    data = list(pairs(rows, pts))
    for start in range(0, len(data), 48):
        batch = data[start : start + 48]
        width = max(n for _, _, _, n in batch)
        idx = torch.tensor([p for _, _, p, _ in batch])[:, None]
        cap = torch.tensor([n for _, _, _, n in batch])[:, None]
        idx = idx + torch.minimum(torch.arange(width)[None], cap - 1)
        source = rgb[idx.flatten()]
        x = torch.cat([model.vision(i.to(device)) for i in source.split(256)])
        x = x.reshape(len(batch), width, -1).repeat_interleave(2, dim=0)
        command = torch.tensor([r["goal"] for a, b, _, _ in batch for r in (a, b)], device=device)
        y = trajectory(model, x, command).cpu().numpy()
        for i, (pos, alt, p, n) in enumerate(batch):
            actual = actions[p : p + n, :N].bool().numpy()
            if alt["variant"] == "prior_slot":
                # Additional reporting only. The paired rollout has already finished.
                expected = np.arange(N) == 9
            elif pos["verb"] == "release":
                expected = np.arange(N) == 8
            else:
                expected = actual.any(0)
            if not (actual & expected).any():
                continue
            status = 1 if alt["outcome"] == "already" else 2
            rec = dict(
                id=pos["id"],
                group=pos["group"],
                fold=pos["fold"],
                verb=pos["verb"],
                item=pos["item"],
                variant=alt["variant"],
                other_item=alt["item"],
                other_verb=alt["verb"],
                n=n,
                same_verb=int(pos["verb"] == alt["verb"]),
            )
            for name, raw in zip(("requested", "control"), y[2 * i : 2 * i + 2, :n]):
                label = raw[:, -3:].argmax(1)
                stop = int(np.flatnonzero(np.r_[label != 0, True])[0])
                active = raw[:stop, :N] > 0
                rec[name + "_event"] = int((active & expected).any())
                rec[name + "_matched_tick"] = int((active & actual[:stop] & expected).any())
                rec[name + "_quiet"] = int(not active.any())
                rec[name + "_stop"] = stop
                rec[name + "_status"] = int(label[stop]) if stop < n else 0
                rec[name + "_margin"] = float((raw[:, -3] - raw[:, -3 + status]).mean())
            rec["suppressed"] = int(rec["requested_event"] and not rec["control_event"])
            rec["paired"] = int(
                rec["suppressed"]
                and rec["control_quiet"]
                and rec["control_status"] == status
                and rec["requested_status"] == 0
            )
            rec["foil_only"] = int(rec["control_event"] and not rec["requested_event"])
            yield rec


@torch.inference_mode()
def evidence_check(model, examples, fold, stage, device):
    _, entries, frames = examples
    known = defaultdict(set)
    for r in entries:
        if r["stage"] <= stage and r["fold"] != fold and r["state"]:
            known[r["family"]].add(r["goal"])
    selected = [r for r in entries if r["stage"] <= stage and r["fold"] == fold]
    for start in range(0, len(selected), 256):
        batch = selected[start : start + 256]
        x = model.vision(frames[[r["index"] for r in batch]].to(device))
        ids = [sorted(known[r["family"]] | {r["goal"]}) for r in batch]
        cmds = torch.tensor([a for seq in ids for a in seq], device=device)
        rep = torch.tensor([len(a) for a in ids], device=device)
        scores = satisfaction(predict_initial(model, x.repeat_interleave(rep, dim=0), cmds))
        offset = 0
        for r, choices in zip(batch, ids):
            v = scores[offset : offset + len(choices)].cpu().numpy()
            offset += len(choices)
            actual = choices.index(r["goal"])
            score = float(v[actual])
            yield dict(
                id=r["id"],
                group=r["group"],
                k=r["k"],
                fold=fold,
                family=r["family"],
                item=r["item"],
                status=r["state"],
                seen=int(r["goal"] in known[r["family"]]),
                support=len(choices),
                margin=round(score, 6),
                correct=int((score > 0) == r["state"]),
                rank=int((v > score).sum()) + 1,
            )


def write(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("banks", nargs="+", type=Path)
    p.add_argument("--evidence", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--pattern", default="fold*_s*.pt")
    p.add_argument("--prefix", default="")
    args = p.parse_args()
    rows, banks, arrays = read_banks(args.banks, check=True)
    ev = read_evidence(args.evidence, rows, args.device) if args.evidence else None
    comparisons, visual = [], []
    for path in sorted(args.run.glob(args.pattern)):
        model, cfg = load_policy(path, args.device)
        f = cfg["fold"]
        require(
            f >= 0 and all(banks.get(k) == v for k, v in cfg["banks"].items()), "Invalid fold or bank"
        )
        hold = schedule([r for r in rows if r["fold"] == f], cfg["stage"])
        groups = set(cfg["groups"] + cfg.get("evidence_groups", []) + cfg.get("point_groups", []))
        require(not groups.intersection(r["group"] for r in hold), "Overlapping groups")
        meta = dict(seed=cfg["seed"], checkpoint=digest(path))
        comparisons.extend(dict(**meta, **item) for item in paired(model, hold, arrays, args.device))
        if ev:
            require(
                not groups.intersection(r["group"] for r in ev[1] if r["fold"] == f), "Holdout overlap"
            )
            visual.extend(
                dict(**meta, **item) for item in evidence_check(model, ev, f, cfg["stage"], args.device)
            )
    require(comparisons or visual, "No comparable examples")
    write(args.run / (args.prefix + "pairs.csv"), comparisons)
    write(args.run / (args.prefix + "outcomes.csv"), visual)
    for variant in sorted({r["variant"] for r in comparisons}):
        b = [r for r in comparisons if r["variant"] == variant]
        print(
            variant,
            len(b),
            {
                k: sum(r[k] for r in b)
                for k in ("requested_event", "control_event", "suppressed", "paired", "foil_only")
            },
        )
    for family in sorted({r["family"] for r in visual}):
        b = [r for r in visual if r["family"] == family and r["seen"]]
        hits = [r for r in b if r["status"] and r["support"] > 1]
        print(
            family,
            len(b),
            "state",
            round(sum(r["correct"] for r in b) / max(1, len(b)), 4),
            "identification",
            len(hits),
            round(sum(r["rank"] == 1 for r in hits) / max(1, len(hits)), 4),
        )


if __name__ == "__main__":
    main()
