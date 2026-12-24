"""Compare original crops against the corresponding held-out model."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("runs", type=Path, help="Parent of grouped0, grouped1, etc.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    m = pd.read_csv(args.data / "crop.csv").drop_duplicates(["sid", "time"])
    raw = np.load(args.data / "crop.npy")
    with torch.inference_mode():
        for f, g in m.groupby("fold"):
            folder = args.runs / f"grouped{f}"
            report = json.loads((folder / "report.json").read_text())
            if report["settings"]["fold"] != f or report["validation"] != len(g):
                raise ValueError("Inconsistent fold metadata")
            net = torch.jit.load(str(folder / "bearing.pt"), map_location="cpu").eval()
            x = torch.tensor(raw[g.index, 8:40, 8:40]).permute(0, 3, 1, 2).float() / 255
            z = (
                sum(
                    torch.view_as_complex(net(x.rot90(k, (2, 3))).contiguous()) * 1j**k
                    for k in range(4)
                )
                / 4
            )
            m.loc[g.index, "pred"] = z.angle().rad2deg().numpy()
            m.loc[g.index, "conf"] = z.abs().numpy()
    m["err"] = abs((m.pred - m.angle + 180) % 360 - 180)
    m["bad"] = (m.conf > 0.85) & (m.err > 30)
    m.to_csv(args.output, mode="x", index=False)
    print(m.groupby("world").bad.sum())


if __name__ == "__main__":
    main()
