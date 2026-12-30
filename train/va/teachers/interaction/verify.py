"""Check model-package parity on real frames without operating an input device."""

import argparse
import json
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from agent.va.model_catalog import package_checksums, read_package
from agent.va.recurrent_policy import Predictor
from . import KEYS, MOUSE_SCALE, SIZE, STEP_MS
from .dataset import N, digest, dump, read_banks, require
from .train import load_policy, schedule


def verification_rows(rows, package, per_variant, stage):
    """Use different demonstrations as fixtures, always include every advertised goal."""
    count = Counter()
    used = set()
    grouped = defaultdict(list)
    for r in schedule(rows, stage):
        grouped[tuple(r["goal"])].append(r)
        if r["stage"] == 2 and stage > 2:
            coarse = schedule([r], 2)[0]
            grouped[tuple(coarse["goal"])].append(coarse)
    for ids in package.goals.values():
        for r in grouped[tuple(ids)]:
            if (r["id"], tuple(ids)) in used:
                continue
            k = (r["variant"], r["verb"])
            if count[k] >= per_variant and any(i == tuple(ids) for _, i in used):
                continue
            count[k] += 1
            used.add((r["id"], tuple(ids)))
            yield r
    require(
        set(i for _, i in used) == set(map(tuple, package.goals.values())),
        "Some goals have no replay examples",
    )


def percentiles(t):
    return {
        k: round(float(v), 4)
        for k, v in zip(("p50", "p95", "p99", "max"), np.percentile(t, [50, 95, 99, 100]))
    }


@torch.inference_mode()
def verify(checkpoint, directory, banks, device, per_variant=3, benchmark=200):
    net, info = load_policy(checkpoint, device)
    pack = read_package(directory)
    meta = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    policy_hash, package_hash = package_checksums(directory)
    require(
        pack.recurrent and (info["fold"] == -1 or pack.recurrent.shadow_only),
        "Invalid recurrent trial package",
    )
    require(
        pack.expected == policy_hash and digest(checkpoint) == meta["source_checkpoint"],
        "Mismatched artifacts",
    )
    require(
        (
            pack.recurrent.keys,
            pack.recurrent.frame_size,
            pack.recurrent.step_ms,
            pack.recurrent.mouse_scale,
            pack.recurrent.hidden_size,
        )
        == (KEYS, SIZE, STEP_MS, MOUSE_SCALE, net.hidden),
        "Manifest mismatch",
    )
    policy = torch.jit.load(str(directory / "policy.pt"), map_location=device).eval()
    predict = Predictor(pack, policy, device)
    rows, hashes, arrays = read_banks(banks, check=True)
    require(info["banks"] == hashes, "Wrong replay data")
    counts = Counter()
    max_diff = 0.0
    max_state_diff = 0.0
    latencies, examples = [], []
    for r in verification_rows(rows, pack, per_variant, info["stage"]):
        counts["episodes"] += 1
        predict.reset()
        goal = list(r["goal"])
        ids = torch.tensor([goal], device=device)
        prev = torch.zeros(1, N + 2, device=device)
        state = torch.zeros(1, 1, net.hidden, device=device)
        for rgb in arrays[0][r["offset"] : r["offset"] + r["length"]]:
            raw, state = net(rgb[None].to(device), ids, prev, state)
            array = raw[0].cpu().numpy()
            expected = ("controls", "done", "failed")[array[-3:].argmax()]
            pred = predict(rgb.numpy(), goal)
            counts["steps"] += 1
            counts[expected] += 1
            max_diff = max(max_diff, float(np.max(np.abs(array - pred["raw"]))))
            np.testing.assert_allclose(array, pred["raw"], rtol=2.0e-4, atol=5.0e-5)
            require(expected == pred["op"], "Terminal output changed")
            if expected != "controls":
                require(
                    not pred["parts"]
                    and predict.goal is None
                    and not predict.state.any()
                    and not predict.previous.any(),
                    "Incorrect termination or reset",
                )
                break
            part = pred["parts"][0]
            keys = [name for name, v in zip(KEYS, array) if v > 0]
            delta = np.rint(np.sinh(array[N : N + 2].astype(float)) * MOUSE_SCALE / predict.sensitivity)
            require(
                part == dict(op="controls", keys=keys, delta=delta.astype(int).tolist()),
                "Control decoding changed",
            )
            prev = torch.cat(((raw[:, :N] > 0).float(), raw[:, N : N + 2]), 1)
            max_state_diff = max(max_state_diff, (predict.state - state).abs().max().item())
            torch.testing.assert_close(predict.state, state, rtol=2.0e-4, atol=5.0e-5)
            if len(examples) < 192:
                examples.append((rgb.numpy(), goal))
    if not examples:
        examples.append((arrays[0][0].numpy(), next(iter(pack.goals.values()))))
    predict.reset()
    for i in range(benchmark + 15):
        frame, cmd = examples[i % len(examples)]
        start = time.perf_counter()
        predict(frame, cmd)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        if i >= 15:
            latencies.append(1000 * (time.perf_counter() - start))
    require(latencies, "No benchmark steps")
    return dict(
        device=str(device),
        torch=str(torch.__version__),
        python=platform.python_version(),
        hardware=torch.cuda.get_device_name() if str(device).startswith("cuda") else platform.machine(),
        threads=torch.get_num_threads(),
        policy_sha256=policy_hash,
        package_sha256=package_hash,
        fold=info["fold"],
        seed=info["seed"],
        shadow_only=pack.recurrent.shadow_only,
        counts=dict(counts),
        advertised_goals_checked=len(pack.goals),
        max_raw_error=max_diff,
        max_hidden_error=max_state_diff,
        prediction_ms=percentiles(latencies),
        timed_steps=len(latencies),
        period_ms=STEP_MS,
        over_period=sum(x > STEP_MS for x in latencies),
        sensitivity=predict.sensitivity,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("banks", type=Path, nargs="+")
    p.add_argument("--device", default="cpu")
    p.add_argument("--per-variant", type=int, default=3)
    p.add_argument("--benchmark", type=int, default=200)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    output = vars(args).pop("output")
    report = verify(**vars(args))
    print(json.dumps(report, indent=2))
    if output:
        dump(output, report)


if __name__ == "__main__":
    main()
