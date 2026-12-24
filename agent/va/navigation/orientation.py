"""Estimate a rotating minimap's offset from simultaneous arrow observations."""

from collections import deque
from math import isfinite
import numpy as np


def wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


class Orientation:
    """Per-stream estimator. A static map cannot identify a rotation offset."""

    def __init__(self):
        self.samples = deque(maxlen=25)
        self.reset()

    def reset(self):
        self.samples.clear()
        self.last = self.offset = None

    def estimate(self, stamp, rotation, arrow):
        if not isfinite(stamp) or not isfinite(rotation):
            self.reset()
            return arrow
        if self.last is not None and not 0 < stamp - self.last <= 0.35:
            self.reset()
        self.last = stamp
        delta = wrap(arrow - rotation)
        if self.offset is not None and abs(wrap(delta - self.offset)) > 20:
            self.samples.clear()
            self.offset = None
        self.samples.append((rotation, delta))
        if self.offset is None and isfinite(delta) and len(self.samples) >= 3:
            angles, offsets = np.asarray(self.samples).T
            valid = np.isfinite(offsets)
            if valid.sum() >= 3 and np.max(abs(wrap(angles[valid] - rotation))) > 16:
                # Unwrap around the current observation before taking a median.
                residual = wrap(offsets[valid] - delta)
                center = np.median(residual)
                if (
                    abs(center) <= 20
                    and np.percentile(abs(wrap(residual - center)), 75) < 10
                ):
                    self.offset = float(wrap(delta + center))
        if self.offset is None:
            return arrow
        return float(wrap(rotation + self.offset))
