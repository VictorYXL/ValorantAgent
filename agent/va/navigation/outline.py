"""Fallback registration by coarse rotation and local contour correlation."""

import cv2
import numpy as np
from .minimap_pose import Pose


def resize(image, n):
    return cv2.resize(image, (n, n), interpolation=cv2.INTER_AREA)


class Outline:
    def __init__(self, locator, path):
        self.locator = locator
        self.refs = {}
        with np.load(path, allow_pickle=False) as data:
            edge = data["edge"]
            self.scale = float(data["scale"])
        for n in (72, 192):
            size = round(len(edge) * n / 384 / self.scale)
            self.refs[n] = np.pad(cv2.GaussianBlur(resize(edge, size), (3, 3), 0.7), n)

    def locate(self, img, step=5):
        grad = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 40, 85)
        grad[self.locator.mask == 0] = 0
        grad[:60] = 0
        density = np.count_nonzero(grad) / np.count_nonzero(self.locator.mask)
        if not 0.008 < density < 0.22:
            return None

        def search(n, angles, center=None, radius=5):
            scale = n / 384
            unit = self.scale / scale
            m = self.locator.center * scale
            obs = resize(grad, n)
            if center is None:
                lo = np.floor(n - m).astype(int)
                hi = lo + len(self.refs[n]) - 2 * n
            else:
                lo = np.round(n - m + np.array(center) / unit).astype(int) - radius
                hi = lo + 2 * radius + 1
            roi = self.refs[n][lo[1] : hi[1] + n - 1, lo[0] : hi[0] + n - 1]
            out = []
            for angle in angles:
                M = cv2.getRotationMatrix2D(tuple(m), -float(angle), 1)
                q = cv2.warpAffine(obs, M, (n, n))
                score = cv2.matchTemplate(roi, q, cv2.TM_CCORR_NORMED)
                _, b, _, loc = cv2.minMaxLoc(score)
                xy = (lo + loc - n + m) * unit
                out.append((b, angle, *xy))
            return sorted(out, reverse=True)

        rough = search(72, range(0, 360, step))
        fine = [search(192, range(a - 3, a + 4), xy)[0] for _, a, *xy in rough[:3]]
        b, a, x, y = max(fine)
        theta = np.deg2rad(a)

        if b < 0.57:
            return None
        # Offset calibration in reference and rotating HUD coordinates.
        x += 3 + 3 * np.sin(theta)
        y += 3 - 3 * np.cos(theta)
        if 0 <= x < self.locator.shape[1] and 0 <= y < self.locator.shape[0]:
            return Pose(
                float(x),
                float(y),
                float((a + 180) % 360 - 180),
                float(b),
                float("inf"),
                self.scale,
            )
        return None
