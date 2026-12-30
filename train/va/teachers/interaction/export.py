"""Export one trained checkpoint for the existing VA console."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from agent.va.model_catalog import package_checksums, read_package
from agent.va.recurrent_config import RecurrentConfig
from utils import trial_goals
from . import KEYS, MOUSE_SCALE, SIZE, STEP_MS
from .dataset import digest, dump, require
from .train import load_policy, schedule, training_rows


def supported(info, paths):
    """Advertise commands with actual action supervision in the training split."""
    data = []
    seen = {}
    for path in paths:
        src = path / "manifest.json"
        require(path.name not in seen, "Duplicate bank")
        seen[path.name] = digest(src)
        data.extend(json.loads(src.read_text(encoding="utf-8"))["events"])
    require(seen == info["banks"], "Checkpoint and bank digests differ")
    train = training_rows(data, info["fold"], info["stage"])
    require(sorted({r["group"] for r in train}) == info["groups"], "Training split changed")
    goals = set(map(tuple, info["goals"]))
    count = Counter()
    for row in train:
        if row["outcome"] != "success" or not (row["buttons"] or row["motion"]):
            continue
        commands = {tuple(row["goal"])}
        if row["stage"] == 2 and info["stage"] > 2:
            commands.add(tuple(schedule([row], 2)[0]["goal"]))
        count.update(commands & goals)
    require(count, "No demonstrated goals to export")
    return count


def export(checkpoint, output, banks, sensitivity=0.3, diagnostic=False, device_trial=False):
    require(not output.exists(), "Use a new directory")
    net, info = load_policy(checkpoint, "cpu")
    require(info["fold"] == -1 or diagnostic, "Fold checkpoints are for diagnosis only")
    require(
        not device_trial or (info["fold"] == -1 and not diagnostic),
        "Diagnostic exports must remain passive",
    )
    require(info["architecture"]["key_count"] == len(KEYS), "Wrong action layout")
    require(
        list(info["architecture"]["field_sizes"]) == [len(v) for v in trial_goals.FIELDS.values()],
        "Wrong goal vocabulary",
    )
    require(all(torch.isfinite(p).all().item() for p in net.state_dict().values()), "Nonfinite weights")
    counts = supported(info, banks)
    goals = {}
    stats = {}
    for ids, count in sorted(counts.items()):
        decoded = trial_goals.decode(list(ids))
        item = decoded["params"]["item_id"]
        name = decoded["task_id"] + " " + trial_goals.ITEM_CODES.get(item, item)
        require(name not in goals, "Duplicate goal encoding")
        goals[name] = list(ids)
        stats[name] = count

    meta = dict(
        protocol="recurrent_v1",
        goal_version=trial_goals.VERSION,
        keys=list(KEYS),
        frame_size=list(SIZE),
        step_ms=STEP_MS,
        mouse_scale=MOUSE_SCALE,
        sensitivity=sensitivity,
        hidden_size=net.hidden,
        shadow_only=not device_trial,
        stage=info["stage"],
        role="research_teacher",
        source_checkpoint=digest(checkpoint),
        fold=info["fold"],
        seed=info["seed"],
        demonstration_counts=stats,
        real_environment_verified=False,
    )
    RecurrentConfig.parse(dict(meta, sha256="0" * 64))
    script = torch.jit.script(net.eval())
    output.mkdir(parents=True, exist_ok=False)
    policy = output / "policy.pt"
    script.save(str(policy))
    meta["sha256"] = digest(policy)
    dump(output / "model.json", meta)
    # Discovery requires goals.json. Make it visible only after writing the policy.
    dump(output / "goals.json", goals)
    package = read_package(output)
    require(package.recurrent.shadow_only == (not device_trial), "Wrong execution mode")
    require(package.goals == goals, "Unexpected goals")
    policy_hash, package_hash = package_checksums(output)
    return dict(
        directory=str(output),
        policy_sha256=policy_hash,
        package_sha256=package_hash,
        parameters=sum(p.numel() for p in net.parameters()),
        goals=len(goals),
        fold=info["fold"],
        step_ms=STEP_MS,
        hidden_size=net.hidden,
        shadow_only=not device_trial,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("banks", type=Path, nargs="+")
    p.add_argument(
        "--diagnostic", action="store_true", help="Export a development fold for offline parity tests"
    )
    p.add_argument(
        "--device-trial",
        action="store_true",
        help="Enable normal F8 execution for authorized single-player trials",
    )
    p.add_argument("--sensitivity", type=float, default=0.3)
    args = p.parse_args()
    print(json.dumps(export(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
