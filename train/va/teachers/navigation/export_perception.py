"""Build a segmented atlas package from a base policy and trained visual models."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from agent.va.navigation.minimap_pose import CenteredLocator


def atlas_image(path):
    rgba = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError(f"Expected 8-bit BGRA atlas at {path}")
    return cv2.multiply(
        cv2.cvtColor(rgba, cv2.COLOR_BGRA2GRAY), rgba[:, :, 3], scale=1 / 255
    )


class Vote(torch.nn.Module):
    def __init__(self, paths):
        super().__init__()
        self.nets = torch.nn.ModuleList(
            [torch.jit.load(str(p), map_location="cpu").eval() for p in paths]
        )

    def forward(self, patch):
        batch = torch.cat([torch.rot90(patch, k, (2, 3)) for k in range(4)])
        z = torch.stack([net(batch) for net in self.nets]).mean(0)
        a, b, c, d = z.chunk(4)
        return torch.stack(
            [
                a,
                torch.stack([-b[:, 1], b[:, 0]], 1),
                -c,
                torch.stack([d[:, 1], -d[:, 0]], 1),
            ]
        ).mean(0)


def landmarks(image):
    points, desc = [], []
    for scale in (0.75, 1.0, 1.25):
        resized = cv2.resize(image, None, fx=scale, fy=scale)
        loc = CenteredLocator(cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR))
        points.append((loc.points + 0.5) / scale - 0.5)
        desc.append(loc.descriptors)
    descriptors = np.concatenate(desc)
    return dict(
        shape=image.shape,
        points=np.concatenate(points),
        descriptors=np.sqrt(
            descriptors / np.maximum(descriptors.sum(1, keepdims=True), 1)
        ),
    )


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    if args.output.exists():
        raise FileExistsError(args.output)
    config = json.loads((args.base / "navigation.json").read_text())
    if (
        config["mode"] != "atlas_scene_v1"
        or "perception" in config
        or not 0 < args.threshold <= 1
    ):
        raise ValueError("Expected a base atlas policy and a calibrated threshold")
    if len(args.atlas) != len(config["atlases"]):
        raise ValueError("Provide one ordered image per atlas")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        out = Path(temp) / "package"
        shutil.copytree(args.base, out)
        for i, path in enumerate(args.atlas):
            image = atlas_image(path)
            ref = CenteredLocator(cv2.imread(str(path), cv2.IMREAD_UNCHANGED))
            target = out / f"{i}_landmarks.npz"
            with np.load(target, allow_pickle=False) as old:
                np.testing.assert_array_equal(image.shape, old["shape"])
                np.testing.assert_allclose(ref.points, old["points"], atol=0.01)
                np.testing.assert_allclose(ref.descriptors, old["descriptors"], atol=1)
            np.savez_compressed(target, **landmarks(image))
        shutil.copyfile(args.segment, out / "segment.pt")
        segment = torch.jit.load(str(out / "segment.pt"), map_location="cpu").eval()
        mask = segment(torch.zeros(1, 3, 384, 384))
        if mask.shape != (1, 1, 384, 384) or not mask.isfinite().all():
            raise ValueError("Invalid segmenter output")
        vote = Vote(args.bearing).eval()
        torch.jit.script(vote).save(str(out / "bearing.pt"))
        probe = torch.rand(2, 3, 32, 32)
        torch.testing.assert_close(
            torch.jit.load(str(out / "bearing.pt"))(probe), vote(probe)
        )
        config.update(perception="segmented_root_v1", bearing_threshold=args.threshold)
        (out / "navigation.json").write_text(json.dumps(config), encoding="utf8")
        (out / "README.txt").write_text(
            "Experimental segmented_root_v1 candidate. Validate before deployment.\n"
        )
        out.rename(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--atlas", type=Path, nargs="+", required=True)
    parser.add_argument("--segment", type=Path, required=True)
    parser.add_argument("--bearing", type=Path, nargs="+", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    run(parser.parse_args())
