"""Extract aligned BGR crops from video frames identified by presentation time."""

import argparse
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd


def extract(root, labels):
    if labels.empty or labels.isna().any().any():
        raise ValueError("Missing annotations")
    if (
        labels.groupby("component").fold.nunique().max() != 1
        or labels.groupby("sid").component.nunique().max() != 1
    ):
        raise ValueError("Recording groups must not cross folds")
    if not np.isfinite(labels[["time", "x", "y", "angle", "fold"]]).all().all():
        raise ValueError("Non-finite annotation")
    if (labels[["x", "y", "fold"]] % 1 != 0).any().any() or (labels.fold < 0).any():
        raise ValueError("Expected integer pixel coordinates and nonnegative folds")
    if labels.duplicated(["sid", "time"]).any():
        raise ValueError("Duplicate recording timestamp")
    crops = np.empty((len(labels), 48, 48, 3), dtype=np.uint8)
    for sid, group in labels.groupby("sid"):
        path = (root / sid / "source/gameplay.mp4").resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Recording outside input directory")
        ordered = group.sort_values("time")
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            stream.thread_count = 3
            for _, window in ordered.groupby(ordered.time.diff().gt(1).cumsum()):
                video.seek(int(window.time.iloc[0] / stream.time_base), stream=stream)
                frames = video.decode(stream)
                for row in window.itertuples():
                    frame = next(
                        (f for f in frames if f.time >= row.time - 0.000001), None
                    )
                    if frame is None or abs(frame.time - row.time) > 0.000001:
                        raise ValueError(f"No frame for {sid} at {row.time}")
                    x, y = int(row.x), int(row.y)
                    if not (24 <= x <= 360 and 24 <= y <= 360):
                        raise ValueError("Crop exceeds minimap bounds")
                    side = round(frame.height * 0.43)
                    image = cv2.resize(
                        frame.to_ndarray(format="bgr24")[:side, :side],
                        (384, 384),
                        interpolation=cv2.INTER_CUBIC,
                    )
                    image[:56] = 0
                    crops[row.Index] = image[y - 24 : y + 24, x - 24 : x + 24]
    return crops


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("recordings", "annotations", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    columns = "sid component world fold time x y angle".split()
    labels = pd.read_csv(
        args.annotations,
        usecols=lambda name: name in columns or name.startswith("excluded_fold_"),
        dtype={"sid": str, "component": str},
    )
    if missing := set(columns) - set(labels):
        parser.error(f"Missing annotation columns: {sorted(missing)}")
    if args.output.exists():
        parser.error("Use a new output directory")
    crops = extract(args.recordings, labels)
    args.output.mkdir(parents=True)
    labels.to_csv(args.output / "crop.csv", index=False)
    np.save(args.output / "crop.npy", crops)
