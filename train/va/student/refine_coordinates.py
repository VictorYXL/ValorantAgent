"""Refit the coordinate layer using recorded shop activations.

The CSV contains run, item, fire (boolean), x and y (absolute predicted
pixels). Features are aligned rows of gated [hidden, hidden squared] from
the same checkpoint. Boxes map item names to [left, top, right, bottom]
in the same pixel space. Hold out entire runs, including substituted orders.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def refine(model, features, rows, boxes, held_out, ridge):
    if features.shape != (len(rows), model.weight.shape[0]):
        raise ValueError("Activation dimensions do not match rows and checkpoint")
    if rows.fire.dtype != bool or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Expected boolean fire and positive finite regularization")
    train = rows.fire & ~rows.run.isin(held_out)
    if not train.any():
        raise ValueError("No training clicks")
    selected = rows.loc[train]
    x = features[torch.tensor(train.to_numpy())].double()
    bounds = np.asarray([boxes[item] for item in selected.item], dtype=float)
    lo, hi = np.split(bounds, 2, axis=1)
    if not (hi > lo).all():
        raise ValueError("Invalid item bounds")
    y = torch.tensor((lo + hi) / 2 - selected[["x", "y"]].to_numpy())
    gram = x.T @ x + ridge * torch.eye(x.shape[1], dtype=x.dtype)
    delta = torch.linalg.solve(gram, x.T @ y) / 256
    if not torch.isfinite(delta).all():
        raise ValueError("Nonfinite coordinate update")
    with torch.no_grad():
        model.weight.add_(delta.to(model.weight))
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "features", "rows", "boxes", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--held-out", type=Path, help="One run identifier per line")
    parser.add_argument("--ridge", type=float, default=0.1)
    args = parser.parse_args()
    model = refine(
        torch.jit.load(str(args.checkpoint), map_location="cpu").eval(),
        torch.load(args.features, map_location="cpu", weights_only=True),
        pd.read_csv(args.rows),
        json.loads(args.boxes.read_text(encoding="utf8")),
        args.held_out.read_text(encoding="utf8").splitlines() if args.held_out else [],
        args.ridge,
    )
    with args.output.open("xb") as stream:
        torch.jit.save(model, stream)
