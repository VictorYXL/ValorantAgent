"""Frame-local registration for centered rotating HUDs. No action state."""

from dataclasses import dataclass
import numpy as np
import cv2 as cv


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    heading_deg: float
    inlier_fraction: float
    residual_px: float
    scale: float


class CenteredLocator:
    cutoff = 80
    channel_spread_limit = 25
    ratio = 0.8
    minimum = 10

    def __init__(self, atlas, center=(0.49, 0.535)):
        self.center = np.array(center) * 384
        self.shape = (
            tuple(atlas["shape"]) if isinstance(atlas, dict) else atlas.shape[:2]
        )
        self.sift = cv.SIFT_create(contrastThreshold=0.012)
        y, x = np.indices((384, 384))
        radius = np.hypot(x - self.center[0], y - self.center[1]) / 384
        self.mask = ((radius < 0.411) & (radius > 0.07)).astype("uint8") * 255
        if isinstance(atlas, dict):
            self.points = atlas["points"]
            self.descriptors = atlas["descriptors"]
            if self.points.shape != (
                len(self.descriptors),
                2,
            ) or self.descriptors.shape[1:] != (128,):
                raise ValueError("Invalid landmark dimensions")
        else:
            self.points, self.descriptors = self.features(atlas, None)
        if self.descriptors is None or len(self.descriptors) < 2:
            raise ValueError("Reference has no features")
        self.matcher = cv.BFMatcher(cv.NORM_L2)

    def features(self, image, mask, spread_limit=None, *, side=None):
        gray = cv.cvtColor(image[:, :, :3], cv.COLOR_BGR2GRAY)
        if image.shape[2] == 4:
            gray = cv.multiply(gray, image[:, :, 3], scale=1 / 255)
        b, g, r = cv.split(image[:, :, :3])
        spread = cv.subtract(cv.max(cv.max(b, g), r), cv.min(cv.min(b, g), r))
        limit = self.channel_spread_limit if spread_limit is None else spread_limit
        edges = ((spread < limit) & (gray > self.cutoff)).astype("uint8") * 255
        if side is not None and side != edges.shape[0]:
            size = (side, side)
            reduced = cv.resize(edges, size, interpolation=cv.INTER_AREA)
            region = cv.resize(mask, size, interpolation=cv.INTER_NEAREST)
            points, descriptors = self.sift.detectAndCompute(reduced, region)
            # Match landmarks in the original pixel-center coordinate system.
            scale = edges.shape[0] / side
            xy = np.array([p.pt for p in points], dtype=np.float64).reshape(-1, 2)
            return ((xy + 0.5) * scale - 0.5).astype(np.float32).astype(np.float64), descriptors
        points, descriptors = self.sift.detectAndCompute(edges, mask)
        return np.array([p.pt for p in points]), descriptors

    def locate(self, bgr):
        if bgr.shape != (384, 384, 3) or bgr.dtype != np.uint8:
            raise ValueError("Expected 384x384 BGR uint8")
        points, desc = self.features(bgr, self.mask)
        if desc is None:
            return None
        pairs = self.matcher.knnMatch(desc, self.descriptors, k=2)
        pose = self.fit(points, pairs, 0.8, 10)
        if pose is not None or self.minimum == 10:
            return pose
        return self.fit(points, pairs, self.ratio, self.minimum)

    def fit(self, points, pairs, ratio, minimum):
        matches = [a for a, b in pairs if a.distance < ratio * b.distance]
        if len(matches) < minimum:
            return None
        x = points[[a.queryIdx for a in matches]]
        y = self.points[[a.trainIdx for a in matches]]
        mat, inliers = cv.estimateAffinePartial2D(
            x, y, method=cv.RANSAC, ransacReprojThreshold=3
        )
        if mat is None or inliers.mean() < 0.25:
            return None
        valid = inliers.ravel().astype(bool)
        x, y = x[valid], y[valid]
        if (
            min(len(np.unique(p.round(), axis=0)) for p in (x, y)) < minimum
            or np.linalg.norm(y.std(0)) <= 40
        ):
            return None
        error = np.median(np.linalg.norm(x @ mat[:, :2].T + mat[:, 2] - y, axis=1))
        u, v = mat @ np.r_[self.center, 1]
        if error >= 2 or not (0 <= u < self.shape[1] and 0 <= v < self.shape[0]):
            return None
        return Pose(
            float(u),
            float(v),
            float(np.degrees(np.arctan2(mat[1, 0], mat[0, 0]))),
            float(inliers.mean()),
            float(error),
            float(np.linalg.norm(mat[:, 0])),
        )


def propagate(locator, pose, previous, current):
    """Track static map features from the current crop back to the preceding one."""
    a, b = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in (current, previous)]
    pts = cv.goodFeaturesToTrack(a, 250, 0.01, 6, mask=locator.mask)
    if pts is None or len(pts) < 15:
        return None
    dst, ok, _ = cv.calcOpticalFlowPyrLK(a, b, pts, None)
    back, rev, _ = cv.calcOpticalFlowPyrLK(b, a, dst, None)
    good = (ok.ravel() * rev.ravel() > 0) & (
        np.linalg.norm((pts - back)[:, 0], axis=1) < 1
    )
    if good.sum() < 15:
        return None
    mat, mask = cv.estimateAffinePartial2D(
        pts[good], dst[good], method=cv.RANSAC, ransacReprojThreshold=1.5
    )
    if mat is None or mask.mean() < 0.6 or abs(np.linalg.norm(mat[:, 0]) - 1) > 0.025:
        return None
    residual = np.linalg.norm(
        pts[good, 0] @ mat[:, :2].T + mat[:, 2] - dst[good, 0], axis=1
    )
    delta = mat @ np.r_[locator.center, 1] - locator.center
    xy = complex(pose.x, pose.y) + complex(*delta) * pose.scale * np.exp(
        1j * np.deg2rad(pose.heading_deg)
    )
    heading = pose.heading_deg + np.rad2deg(np.arctan2(mat[1, 0], mat[0, 0]))
    if not (0 <= xy.real < locator.shape[1] and 0 <= xy.imag < locator.shape[0]):
        return None
    return Pose(
        xy.real,
        xy.imag,
        float(heading),
        float(mask.mean()),
        float(np.median(residual)),
        pose.scale,
    )
