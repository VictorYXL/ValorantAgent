"""Summarize first-decision replay metrics without pooling different seeds."""

import argparse
from pathlib import Path

from .dataset import load_rows, require


def fraction(rows, check):
    return f"{sum(bool(check(r)) for r in rows)}/{len(rows)}" if rows else "-"


def scores(run, seed):
    def read(name):
        path = run / name
        if not path.exists():
            return []
        return [r for r in load_rows(path) if int(r["seed"]) == seed]

    replay = read("replay.csv")
    normal = [r for r in replay if r["style"] == "normal"]
    require(normal, "Missing normal replay")
    seen = {(r["id"], r["goal"]) for r in normal}
    require(len(seen) == len(normal), "Multiple rows for the same goal and event")
    fingerprints = {r["checkpoint"] for r in normal}
    coarse = read("coarse.csv")
    pairs = read("pairs.csv")
    probes = read("probes.csv")
    require(
        all(r["checkpoint"] in fingerprints for r in coarse + pairs + probes),
        "Reports from different checkpoints",
    )

    def subset(*variants):
        return [r for r in normal if r["variant"] in variants]

    def weapons(rows):
        return [
            r
            for r in rows
            if r["style"] == "normal" and r["button_label"] == "1" and r["variant"] in ("swap", "empty")
        ]

    def overlap(r):
        return r["aligned"] == "1" and r["f_starts"] == "1" and int(r["f_tp"]) > 0

    def ordered(r):
        return r["strict"] == r["g_starts"] == r["four_starts"] == "1" and int(r["first_g"]) < int(
            r["change"]
        )

    def release(r):
        return (
            r["aligned"] == r["g_starts"] == "1"
            and int(r["first_g"]) < int(r["change"])
            and r["key_one"] == r["key_two"] == "0"
        )

    return dict(
        run=run.name,
        seed=seed,
        folds=len({r["fold"] for r in normal}),
        approach=fraction(subset("approach"), lambda r: int(r["move_aligned"])),
        ordered=fraction(subset("throw"), ordered),
        wrong_first=fraction(subset("throw"), lambda r: int(r["wrong_first"])),
        held_idle=fraction(subset("held"), lambda r: r["done"] == r["no_input"] == "1"),
        absent_idle=fraction(subset("empty_hands"), lambda r: r["failed"] == r["no_input"] == "1"),
        weapon=fraction(weapons(normal), overlap),
        generic=fraction(weapons(coarse), overlap),
        release=fraction(subset("active_release"), release),
        paired=fraction([r for r in pairs if r["variant"] == "prior_slot"], lambda r: int(r["paired"])),
        channel=fraction(subset("channel"), lambda r: overlap(r) and float(r["f_iou"]) >= 0.9),
        frozen_done=fraction([r for r in replay if r["style"] == "freeze"], lambda r: int(r["done"])),
        stalled_done=fraction([r for r in replay if r["style"] == "stall"], lambda r: int(r["done"])),
        interrupted_done=fraction(
            [r for r in probes if r["outcome"] == "interrupted"], lambda r: int(r["done"])
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    args = p.parse_args()
    header = False
    for run in args.runs:
        seeds = sorted({int(r["seed"]) for r in load_rows(run / "replay.csv")})
        for seed in seeds:
            row = scores(run, seed)
            if not header:
                print(*row)
                header = True
            print(*row.values())


if __name__ == "__main__":
    main()
