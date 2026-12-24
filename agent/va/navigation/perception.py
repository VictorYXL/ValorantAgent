"""Optional learned minimap segmentation and vector bearing inference."""

import cv2
import numpy as np
import torch


class LandmarkMatcher:
    """Compare RootSIFT matches against a distinct physical landmark."""

    def __init__(self, reference):
        self.points = reference.points
        self.matcher = reference.matcher

    def knnMatch(self, q, t, k):
        if k != 2:
            raise ValueError("Expected a nearest-neighbor ratio test")
        query = np.sqrt(q / np.maximum(q.sum(1, keepdims=True), 1))
        matches = self.matcher.knnMatch(query, t, k=8)
        if not matches:
            return []
        ids = np.array([[m.trainIdx for m in row] for row in matches])
        xy = self.points[ids]
        distinct = ((xy - xy[:, :1]) ** 2).sum(-1) > 9
        return [(row[0], row[j]) for row, j in zip(matches, distinct.argmax(1)) if j]


class Perception:
    def __init__(self, path, device, threshold, *, raw=False):
        if not 0 < threshold <= 1:
            raise ValueError("Invalid bearing threshold")
        self.threshold = threshold
        self.device = device
        self.segment = None
        if not raw:
            self.segment = torch.jit.load(
                str(path / "segment.pt"), map_location=device
            ).eval()
        self.vote = torch.jit.load(str(path / "bearing.pt"), map_location="cpu").eval()
        with torch.inference_mode():
            for _ in range(3):
                if self.segment is not None:
                    self.segment(torch.zeros(1, 3, 384, 384, device=device))
                self.vote(torch.zeros(1, 3, 32, 32))

    @torch.inference_mode()
    def geometry(self, image):
        if self.segment is None:
            return image
        x = torch.from_numpy(image).to(self.device).permute(2, 0, 1)[None].float() / 255
        prob = self.segment(x)[0, 0].sigmoid().cpu().numpy()
        return cv2.cvtColor((prob * 180).astype("uint8"), cv2.COLOR_GRAY2BGR)

    @torch.inference_mode()
    def bearing(self, image, peak):
        x, y = int(peak.real), int(peak.imag)
        if not (16 <= x < image.shape[1] - 16 and 16 <= y < image.shape[0] - 16):
            return None, 0.0
        if self.segment is None:
            crop = cv2.getRectSubPix(image, (32, 32), (float(peak.real), float(peak.imag)))
        else:
            crop = image[y - 16 : y + 16, x - 16 : x + 16]
        patch = torch.from_numpy(crop).permute(2, 0, 1)[None].float() / 255
        v = self.vote(patch)[0]
        return float(np.rad2deg(np.arctan2(v[1].item(), v[0].item()))), float(v.norm())
