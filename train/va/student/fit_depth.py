"""Fit an arrival depth head from complete region crossings.

CSV rows must be chronological within each globally unique seq. travel_px is
displacement from entry, remaining is graph distance to the goal, and progress
is displacement divided by maximum displacement in the crossing. Both distances
use atlas pixels. Exclude interrupted tracks and returns to the source region.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize


class Depth(torch.nn.Module):
    def __init__(self, coefficients):
        super().__init__()
        self.register_buffer("coef", torch.as_tensor(coefficients, dtype=torch.float32))

    def forward(self, travel: torch.Tensor, entry: torch.Tensor):
        return (
            self.coef[0] * travel.log1p()
            + self.coef[1] * entry.log1p()
            + self.coef[2]
        )


def fit(rows):
    columns = ["seq", "travel_px", "remaining", "progress"]
    data = rows[columns]
    values = data[columns[1:]].to_numpy(dtype=float)
    if data.empty or data.seq.isna().any() or not np.isfinite(values).all():
        raise ValueError("Expected finite observations with sequence IDs")
    if (values < 0).any() or (data.progress > 1).any():
        raise ValueError("Invalid distance or progress")
    groups = data.groupby("seq")
    if (groups.travel_px.first() != 0).any() or (groups.progress.max() != 1).any():
        raise ValueError("Expected complete crossings starting at zero displacement")

    def signed(travel, entry, positive):
        x = np.c_[np.log1p(travel), np.log1p(entry), np.ones(len(data))]
        return x * np.where(positive, 1, -1)[:, None]

    features = [signed(values[:, 0], groups.remaining.transform("first"), values[:, 2] >= 0.5)]
    weight = 1 / groups.seq.transform("size").to_numpy()
    weights = [weight]
    # Sample shorter routes starting at observed points along each crossing.
    distance = values[:, 1]
    for fraction in (0.0, 0.5, 0.85, 1.0):
        positive = (fraction >= 0.5) | (distance == 0)
        features.append(signed(distance * fraction, distance, positive))
        weights.append(0.1 * weight)
    x = np.vstack(features)
    w = np.concatenate(weights)

    def loss(b):
        return w @ np.logaddexp(0, -x @ b) + 0.1 * (b @ b)

    result = minimize(loss, np.zeros(3), bounds=[(0, None), (None, None), (None, None)])
    if not result.success:
        raise RuntimeError(result.message)
    return torch.jit.script(Depth(result.x).eval())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crossings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = fit(pd.read_csv(args.crossings))
    with args.output.open("xb") as stream:
        torch.jit.save(model, stream)
