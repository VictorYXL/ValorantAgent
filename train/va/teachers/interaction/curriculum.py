"""Reproduce the four-stage interaction baseline or its matched joint control."""

import argparse
from pathlib import Path

from . import train

BANKS = (("spike1", "counter1"), ("weapon2", "release2"), ("counter3",), ("orb1",))
# Optimizer steps, auxiliary-only steps, sequence length, peak learning rate.
PHASES = (
    (460, 300, 44, 0.00125),
    (400, 120, 44, 0.00087),
    (550, 280, 44, 0.00078),
    (550, 140, 76, 0.00065),
)


def arguments(data, output, phase, joint=False, seed=51, full=False, device="cuda"):
    stage = len(PHASES) if joint else phase
    steps, pretrain, length, rate = PHASES[phase - 1]
    banks = [data / "banks" / name for group in BANKS[:stage] for name in group]
    args = [
        output / f"phase{phase}",
        *banks,
        "--stage",
        stage,
        "--seed",
        seed,
        "--device",
        device,
        "--steps",
        steps,
        "--pretrain",
        pretrain,
        "--length",
        length,
        "--lr",
        rate,
        "--hidden",
        192,
        "--width",
        24,
        "--batch",
        18,
        "--reference",
        "--recurrent-only",
        "--vision-type",
        "spatial",
        "--visual-scale",
        0.35,
        "--command-scale",
        1.75,
        "--coarse",
        0.1,
        "--augment",
        0.14,
        "--stretch",
        0.24,
        "--freeze",
        0.1,
        "--feedback",
        0.21,
        "--balance",
        0.7,
        "--risk",
        0.62,
        "--grace",
        2,
        "--gain",
        1.8,
        "--satisfied",
        0.32,
        "--negative",
        0.3,
        "--event",
        0.95,
        "--timing",
        0.008,
        "--segments",
        0.22,
        "--order",
        0.075,
        "--coupling",
        0.16,
        "--points",
        data / "ground" / "points1",
        "--point-weight",
        0.041,
        "--evidence",
        data / "visual_labels" / "events",
        "--evidence-weight",
        0.25,
    ]
    if full:
        args.extend(["--fold", -1])
    if phase > 1:
        args.extend(["--init", output / f"phase{phase-1}"])
    return list(map(str, args))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, help="Root of the frozen banks and auxiliary labels")
    p.add_argument("output", type=Path)
    p.add_argument("--joint", action="store_true", help="Expose all goals from the first update")
    p.add_argument("--full", action="store_true", help="Fit all development groups, without validation")
    p.add_argument("--seed", type=int, default=51)
    p.add_argument("--device", default="cuda")
    p.add_argument("--end", type=int, default=4, choices=range(1, 5))
    args = p.parse_args()
    for phase in range(1, args.end + 1):
        train.main(
            arguments(args.data, args.output, phase, args.joint, args.seed, args.full, args.device)
        )


if __name__ == "__main__":
    main()
