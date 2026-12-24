"""Combine selected output rows from compatible unified VA action heads."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch

from agent.va.model_catalog import read_package


def compact(head):
    """Remove disconnected units and share identical affine inputs before SiLU."""
    layers = list(head.children())
    for i in (2, 0):
        layer, following = layers[i], layers[i + 2]
        used = following.weight.ne(0).any(dim=0)
        if not used.any():
            used[0] = True
        layer.weight.set_(layer.weight[used])
        layer.bias.set_(layer.bias[used])
        following.weight.set_(following.weight[:, used].contiguous())
    for i in (0, 2):
        layer, following = layers[i], layers[i + 2]
        affine = torch.cat([layer.weight, layer.bias[:, None]], dim=1)
        unique, indices = torch.unique(affine, dim=0, return_inverse=True)
        if len(unique) == len(affine):
            continue
        # Retain first-use order to limit changes in floating-point accumulation.
        first = indices.new_full((len(unique),), len(indices))
        first.scatter_reduce_(0, indices, torch.arange(len(indices)), reduce="amin")
        order = first.argsort()
        combined = following.weight.new_zeros(following.weight.size(0), len(unique))
        combined.index_add_(1, indices, following.weight)
        layer.weight.set_(unique[order, :-1].contiguous())
        layer.bias.set_(unique[order, -1].contiguous())
        following.weight.set_(combined[:, order].contiguous())


@torch.no_grad()
def merge(source, donor, output, rows):
    if output.exists():
        raise FileExistsError(output)
    left, right = (read_package(p) for p in (source, donor))
    if (
        left.protocol != "unified_v1"
        or right.protocol != left.protocol
        or left.goals != right.goals
        or left.sequences != right.sequences
    ):
        raise ValueError("Expected compatible unified packages with matching goals")

    def load(path):
        return torch.jit.load(str(path / "policy.pt"), map_location="cpu").eval()

    policy, other = load(source), load(donor)
    prefix = "head.parent.base.head."
    a, b = policy.state_dict(), other.state_dict()
    if a.keys() != b.keys() or any(
        a[k].dtype != b[k].dtype
        or (not k.startswith(prefix) and not torch.equal(a[k], b[k]))
        for k in a
    ):
        raise ValueError("Shared encoder, embeddings and remaining policy must match")
    heads = [m.head.parent.base.head for m in (policy, other)]
    for head in heads:
        if [layer.original_name for layer in head.children()] != [
            "Linear",
            "SiLU",
            "Linear",
            "SiLU",
            "Linear",
        ]:
            raise ValueError("Unsupported action head")
    width = a[prefix + "4.bias"].numel()
    if (
        not rows
        or len(set(rows)) != len(rows)
        or min(rows) < 0
        or max(rows) >= width
        or b[prefix + "4.bias"].numel() != width
    ):
        raise ValueError("Expected distinct output rows within the shared action space")
    features = a[prefix + "0.weight"].shape[1]
    x = torch.randn(512, features, generator=torch.Generator().manual_seed(42))
    expected = heads[0](x)
    expected[:, rows] = heads[1](x)[:, rows]
    # Preserve the two nonlinear transformations in a single wider network.
    for key, param in heads[0].named_parameters():
        src = b[prefix + key]
        if key == "2.weight":
            merged = torch.block_diag(param, src)
        elif key == "4.weight":
            first, second = param.clone(), torch.zeros_like(src)
            first[rows] = 0
            second[rows] = src[rows]
            merged = torch.cat([first, second], dim=1)
        elif key == "4.bias":
            merged = param.clone()
            merged[rows] = src[rows]
        else:
            merged = torch.cat([param, src])
        param.set_(merged)

    compact(heads[0])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "package"
        stage.mkdir()
        for asset in source.iterdir():
            if (
                asset.is_file()
                and asset.name not in {"policy.pt", "model.json"}
                and (asset.suffix.lower() in {".json", ".pt", ".npz", ".png"})
            ):
                shutil.copyfile(asset, stage / asset.name)
        path = stage / "policy.pt"
        policy.save(str(path))
        config = json.loads((source / "model.json").read_text(encoding="utf8"))
        config["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (stage / "model.json").write_text(
            json.dumps(config, ensure_ascii=False), encoding="utf8"
        )
        read_package(stage)
        result = load(stage).head.parent.base.head(x)
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "donor", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rows", type=int, nargs="+", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    merge(args.source, args.donor, args.output, args.rows)
