"""Paired offline relative-turn diagnostics for recorded, time-aligned inputs."""

import argparse
from pathlib import Path
import pandas as pd


def wrap(delta):
    return (delta + 180) % 360 - 180


def evaluate(frames):
    if (
        frames.duplicated(["sid", "time"]).any()
        or frames.groupby("sid").world.nunique().gt(1).any()
    ):
        raise ValueError("Expected one world per recording and unique times")
    d = frames.sort_values(["sid", "time"]).reset_index(drop=True)
    adjacent = d.sid.eq(d.sid.shift()) & d.time.diff().between(0.05, 0.25)
    mouse = d.mouse.diff()
    rotation = d.rot.diff()
    registered = adjacent & rotation.notna() & mouse.notna()
    valid = d.pred.notna() & d.conf.gt(0.85)
    teacher = d.angle.notna()
    paired = (
        registered
        & valid
        & valid.shift(fill_value=False)
        & teacher
        & teacher.shift(fill_value=False)
    )
    errors = {
        key: wrap(d[key].diff() + rotation - mouse).abs() for key in ["angle", "pred"]
    }
    rows = []
    for world in d.world.unique():
        for name, select in [("all", adjacent), ("turn", wrap(mouse).abs() > 10)]:
            scope = select & adjacent & d.world.eq(world)
            common = scope & paired
            row = dict(
                world=world,
                subset=name,
                pairs=int(scope.sum()),
                registered=int((scope & registered).sum()),
                shared=int(common.sum()),
                sessions=d.sid[common].nunique(),
            )
            for key, values in errors.items():
                sample = values[common]
                row[key + "_median"] = sample.median()
                row[key + "_p90"] = sample.quantile(0.9)
                row[key + "_over20"] = int((sample > 20).sum())
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    args = parser.parse_args()
    print(evaluate(pd.read_csv(args.frames)).to_string(index=False))
