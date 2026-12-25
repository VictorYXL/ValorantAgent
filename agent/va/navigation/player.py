"""Project learned player locations through the minimap registration."""

from dataclasses import replace

import numpy as np
import torch


class CenteredPlayer:
    """A rotating HUD locked to the player directly encodes position and yaw."""

    perception = orientation = None
    use_arrow = False
    heading_valid = True
    heading_log = {"source": "centered_rotation"}

    def reset(self):
        pass

    def locate(self, image, anchor, center, stamp):
        return anchor


class PlayerLocator:
    perception = None

    def __init__(
        self,
        path,
        device,
        use_arrow=False,
        log_motion=False,
        arrow_weight=0.0,
        center_prior_cells=0.0,
        fuse_orientation=False,
        refine_bearing_crop=False,
    ):
        self.refine_bearing_crop = refine_bearing_crop
        self.orientation = None
        if fuse_orientation:
            from .orientation import Orientation

            self.orientation = Orientation()
        self.center_prior_cells = float(center_prior_cells)
        self.arrow_weight = float(arrow_weight)
        self.log_motion = log_motion
        self.use_arrow = use_arrow
        self.masked_bearing = False
        self.device = device
        self.model = torch.jit.load(str(path), map_location=device).eval()
        self.reset()

    def reset(self):
        if self.orientation is not None:
            self.orientation.reset()
        self.memory_pose = None
        self.heading_log = None
        self.previous = None
        self.bearing = None
        self.heading_valid = False

    @torch.inference_mode()
    def locate(self, image, anchor, center, stamp):
        if anchor is None:
            self.reset()
            return None
        heat = self.model(torch.from_numpy(image[None]).to(self.device))
        peaks = torch.nn.functional.max_pool2d(heat, 7, 1, 3)
        values, indices = heat.masked_fill(heat != peaks, -torch.inf).flatten().topk(4)
        score = values.cpu().numpy()
        if not np.isfinite(score).all():
            self.reset()
            return None
        y, x = np.divmod(indices.cpu().numpy(), heat.shape[-1])
        uv = (x + 1j * y) * (image.shape[1] / heat.shape[-1])
        rotation = anchor.scale * np.exp(1j * np.deg2rad(anchor.heading_deg))
        points = complex(anchor.x, anchor.y) + (uv - complex(*center)) * rotation
        if self.previous is not None:
            last, candidates, weights = self.previous
            dt = stamp - last
            if 0 < dt <= 0.35:
                distance = np.abs(candidates[:, None] - points)
                speed_sq = (distance / (85 * dt)) ** 2
                penalty = (
                    0.5 * np.log1p(speed_sq)
                    if self.log_motion
                    else 3 * np.minimum(1, speed_sq)
                )
                score += (weights[:, None] - penalty).max(axis=0)
        arrows = {}
        if self.use_arrow and self.arrow_weight > 0:
            from .bearing import arrow_offset

            # Only candidates within the maximum possible bonus can win now.
            # Score all four to keep the motion prior consistent on later frames.
            for i, point in enumerate(uv):
                arrows[i] = arrow_offset(image, point)
                if arrows[i] is not None:
                    score[i] += self.arrow_weight * np.clip(
                        (arrows[i][1] - 10) / 25, 0, 1
                    )
        self.previous = stamp, points, score - score.max()
        position = points[score.argmax()]
        if self.center_prior_cells > 0:
            # Reduce heatmap quantization near the HUD center without moving
            # off-center detections or shifting the crop used for heading.
            offset = uv[score.argmax()] - complex(*center)
            sigma = self.center_prior_cells * image.shape[1] / heat.shape[-1]
            confidence = -np.expm1(-0.5 * (abs(offset) / sigma) ** 4)
            position = complex(anchor.x, anchor.y) + offset * rotation * confidence
        if self.perception is not None:
            winner = score.argmax()
            crop = uv[winner]
            if hasattr(self.model, "refine"):
                # Existing spatial memories were indexed with the heatmap estimate.
                self.memory_pose = replace(anchor, x=float(position.real), y=float(position.imag))
                col, row = int(crop.real), int(crop.imag)
                patch = np.pad(image, ((16, 16), (16, 16), (0, 0)))[
                    row : row + 32, col : col + 32
                ]
                delta = self.model.refine(torch.from_numpy(patch[None]).to(self.device))
                crop += complex(*delta[0].tolist())
                position = complex(anchor.x, anchor.y) + (crop - complex(*center)) * rotation
            elif self.refine_bearing_crop:
                # Refine only the orientation patch, preserving the pose used for arrival.
                u, v = x[winner], y[winner]
                left, top = max(0, u - 5), max(0, v - 5)
                grid = heat.reshape(*heat.shape[-2:])
                patch = grid[top : v + 6, left : u + 6].cpu().numpy()
                weights = np.exp(patch - patch.max())
                yy, xx = np.indices(patch.shape)
                cells = xx + left + 1j * (yy + top)
                crop = (
                    (cells * weights).sum()
                    / weights.sum()
                    * (image.shape[1] / heat.shape[-1])
                )
            angle, conf = self.perception.bearing(image, crop)
            self.heading_valid = angle is not None and conf > self.perception.threshold
            self.heading_log = dict(source="vector", angle=angle, conf=conf)
            heading = anchor.heading_deg + (angle if self.heading_valid else 0.0)
            return replace(
                anchor,
                x=float(position.real),
                y=float(position.imag),
                heading_deg=heading,
            )
        heading = anchor.heading_deg
        self.heading_valid = True
        if self.use_arrow:
            from .bearing import arrow_offset

            result = (
                arrows[score.argmax()]
                if arrows
                else arrow_offset(image, uv[score.argmax()])
            )
            # Rescore only the selected peak, preserving position and motion history.
            if self.masked_bearing and (result is None or result[1] < 25):
                result = arrow_offset(image, uv[score.argmax()], masked=True)
            arrow_state = "missing" if result is None else "low_confidence"
            source = "unavailable"
            if result is not None and result[1] >= 25:
                arrow_state = "accepted"
                source = "arrow"
                heading += result[0]
                self.bearing = stamp, heading
            elif self.bearing and 0 < stamp - self.bearing[0] <= 0.25:
                source = "cached"
                heading = self.bearing[1]
            else:
                self.bearing = None
                self.heading_valid = False
            if self.orientation is not None:
                # Cached direction is a fallback, not independent calibration evidence.
                fresh = self.bearing is not None and self.bearing[0] == stamp
                fused = self.orientation.estimate(
                    stamp, anchor.heading_deg, heading if fresh else np.nan
                )
                if np.isfinite(fused):
                    heading = fused
                    self.heading_valid = True
                    if self.orientation.offset is not None:
                        source = "calibrated"
            self.heading_log = dict(
                source=source,
                arrow_state=arrow_state,
                margin=float(result[1]) if result is not None else None,
                relative_deg=float(result[0]) if result is not None else None,
                rotation_deg=float(anchor.heading_deg),
                heading_deg=float(heading) if self.heading_valid else None,
                offset_deg=(
                    self.orientation.offset if self.orientation is not None else None
                ),
            )
        return replace(
            anchor, x=float(position.real), y=float(position.imag), heading_deg=heading
        )
