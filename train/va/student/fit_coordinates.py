"""Fit a quadratic residual to the frozen unified policy's coordinate outputs.

Run fit_coordinates.py POLICY FEATURES OUTPUT [--device cuda] with a forward-only
e7 TorchScript policy. OUTPUT must be a new file. Rebuild FEATURES for each
base checkpoint. Use training sources only, splitting by recording group before
computing targets. Save a dictionary of float64 tensors with torch.save.

Use the 256 activations before the final base.head projection as h.
For examples whose predictions should stay fixed, store sqrt(sample_weight)*h
as preserve and sqrt(sample_weight)*h.square() as preserve_squared.
For history-masked examples store h as augmented and the desired normalized
coordinate minus the base prediction (columns 4 and 5) as residual [N,2].
Use external and external_residual for a second independently weighted set.
The exported policy applies the correction through the existing continuous
output gate. Recheck action timing and coordinate accuracy before packaging.
"""

import argparse
from pathlib import Path
import torch


def expand(x):
    return torch.cat([x, x.square()], 1)


def fit(data, ridge, weight):
    # Preservation rows have already been weighted after expansion.
    a = torch.cat([data["preserve"], data["preserve_squared"]], 1)
    x = expand(data["augmented"])
    c = expand(data["external"])
    gram = (
        a.T @ a + x.T @ x + ridge * torch.eye(a.size(1), device=a.device, dtype=a.dtype)
    )
    rhs = x.T @ data["residual"]
    w = torch.linalg.solve(
        gram + weight * c.T @ c, rhs + weight * c.T @ data["external_residual"]
    )
    if w.shape != (512, 2) or not w.isfinite().all():
        raise ValueError("Invalid coordinate regression")
    return w.float()


class Export(torch.nn.Module):
    def __init__(self, m, w):
        super().__init__()
        self.enc = m.enc
        self.head = m.head
        self.hidden = torch.nn.Sequential(
            *list(m.head.parent.base.head.children())[:-1]
        )
        self.register_buffer("weight", w)

    def forward(self, x, g, c):
        v = self.enc.mlp(
            self.enc.efficientnet_preprocess(
                (x.contiguous().to(torch.bfloat16) / 255).float()
            ).flatten(1)
        ).float()
        ctx = torch.cat([c[:, :4], c[:, 16:20]], 1)
        o = self.head(v, g, ctx, torch.cat([c[:, 4:16], c[:, 20:]], 1))
        base = self.head.parent.base
        f = self.hidden(
            torch.cat(
                [base.visual(v), base.emb(g + base.offset).flatten(1), ctx * 5], 1
            )
        )
        correction = torch.cat([f, f.square()], 1) @ self.weight
        xy = o[:, 4:6] + correction * self.head.cont(o[:, 3:4]).sigmoid()
        return torch.cat([o[:, :4], xy, o[:, 6:]], 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "features", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ridge", type=float, default=1000.0)
    parser.add_argument("--weight", type=float, default=4.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.ridge <= 0 or args.weight < 0:
        parser.error("Expected positive ridge and nonnegative weight")
    data = torch.load(args.features, map_location=args.device, weights_only=True)
    w = fit(data, args.ridge, args.weight)
    m = torch.jit.load(str(args.policy), map_location=args.device).eval()
    if hasattr(m, "navigate"):
        parser.error("Only forward-only unified policies are supported")
    model = torch.jit.script(Export(m, w).eval())
    with args.output.open("xb") as stream:
        torch.jit.save(model, stream)


if __name__ == "__main__":
    main()
