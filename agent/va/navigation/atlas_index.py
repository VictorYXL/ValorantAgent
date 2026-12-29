"""Frame-local registration against a collection of landmark datasets."""

from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

from .minimap_pose import CenteredLocator


class AtlasIndex:
    def __init__(self, atlases):
        if not atlases:
            raise ValueError("At least one atlas is required")
        self.references = {key: CenteredLocator(data) for key, data in atlases.items()}

    retry_channel_spread_limit = None
    batched = None
    feature_side = 384
    parallel_features = False
    retry_hint = False
    _pool = None
    _secondary = None

    def close(self):
        self.retry_hint = False
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
            self._secondary = None

    def locate(self, minimap_bgr):
        """Return (atlas key, pose), or None for missing or ambiguous evidence."""
        self.ambiguous = False
        if minimap_bgr is None:
            return None
        if minimap_bgr.shape != (384, 384, 3) or minimap_bgr.dtype != np.uint8:
            raise ValueError("Expected 384x384 BGR uint8")
        image = minimap_bgr.copy()
        image[:56] = 0
        result = self._locate_at_size(image, self.feature_side)
        if result is None and not self.ambiguous and self.feature_side < 384:
            result = self._locate_at_size(image, 384)
        return result

    def _locate_at_size(self, image, side):
        extractor = next(iter(self.references.values()))
        job = None
        if self.parallel_features and self.retry_hint:
            try:
                if self._pool is None:
                    # A worker owns its SIFT instance. Never mutate the primary cutoff there.
                    ref = dict(
                        shape=extractor.shape,
                        points=extractor.points,
                        descriptors=extractor.descriptors,
                    )
                    self._secondary = CenteredLocator(ref)
                    self._secondary.channel_spread_limit = (
                        self.retry_channel_spread_limit or extractor.channel_spread_limit
                    )
                    self._secondary.cutoff = 95
                    self._pool = ThreadPoolExecutor(1, thread_name_prefix="atlas")
                job = self._pool.submit(self._secondary.features, image, extractor.mask, side=side)
            except (RuntimeError, cv2.error):
                self.close()
        self.retry_hint = False
        try:
            return self._match(image, extractor, job, side)
        finally:
            if job is not None:
                job.cancel()

    def _match(self, image, extractor, job, side):
        for cutoff in (80, 95):
            extractor.cutoff = cutoff
            self.retry_hint = cutoff == 95
            limit = self.retry_channel_spread_limit if self.retry_hint else None
            if self.retry_hint and job is not None:
                try:
                    points, descriptors = job.result()
                except (RuntimeError, cv2.error):
                    points, descriptors = extractor.features(image, extractor.mask, limit, side=side)
            else:
                points, descriptors = extractor.features(image, extractor.mask, limit, side=side)
            if descriptors is None:
                continue
            found = None
            batch = self.batched(descriptors) if self.batched is not None else None
            for i, (key, reference) in enumerate(self.references.items()):
                if batch is None:
                    matches = reference.matcher.knnMatch(
                        descriptors, reference.descriptors, k=2
                    )
                else:
                    matches = self.batched.pairs(batch[i], 0.86)
                pose = reference.fit(points, matches, 0.8, 10) or reference.fit(
                    points, matches, 0.86, 7
                )
                if pose is None:
                    continue
                if found is not None:
                    self.ambiguous = True
                    return None
                found = key, pose
            if found is not None:
                return found
        return None
