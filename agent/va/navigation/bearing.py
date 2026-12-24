"""Read the player arrow in a normalized minimap, independently of map rotation."""

import cv2
import numpy as np

_dy, _dx = np.mgrid[-18:19, -18:19]
_radius = np.hypot(_dx, _dy)
_r = _radius[10:27, 10:27]
_RING = (
    np.exp(-(((_r - 6.8) / 1.25) ** 2)) - 0.4 * np.exp(-(((_r - 4) / 2) ** 2))
).astype("f")
_DIRECTIONS = np.exp(1j * np.arange(72) * np.pi / 36)
_q = (_dx + 1j * _dy)[..., None] * _DIRECTIONS.conj()
_MASK = (
    (_radius[..., None] > 7.5) & (_q.real + abs(_q.imag) < 11.7) & (_q.real > 6)
).astype("f")
_MASK /= _MASK.sum(axis=(0, 1))


def arrow_offset(image, uv, *, masked=False):
    """Return clockwise degrees from screen up and peak separation."""
    x, y = int(uv.real), int(uv.imag)
    if not (18 <= x < image.shape[1] - 18 and 18 <= y < image.shape[0] - 18):
        return None
    b, g, r = cv2.split(image[y - 18 : y + 19, x - 18 : x + 19].astype("f"))
    light = np.minimum(r, g)
    weight = (light - 135).clip(0, 100) * (1 + (light - b).clip(0, 100) / 80)
    result = _match_arrow(weight)
    if result is not None and result[1] >= 25:
        return result
    # Bright coloured markers can obscure the neutral player rim.
    neutral = (np.minimum(light, b) - 170).clip(0, 85) * 2
    candidate = _match_arrow(neutral)
    if candidate is not None and candidate[1] >= 25:
        return candidate
    if masked:
        visible = (np.maximum(np.maximum(r, g), b) - np.minimum(light, b)) < 50
        candidate = _match_arrow(neutral, visible)
        if candidate is not None and candidate[1] >= 25:
            return candidate
    return result


def _match_arrow(weight, visible=None):
    match = cv2.matchTemplate(weight, _RING, cv2.TM_CCORR)
    row, col = np.unravel_index(match.argmax(), match.shape)
    if max(abs(row - 10), abs(col - 10)) > 7:
        return None
    patch = np.roll(weight, (10 - row, 10 - col), axis=(0, 1))
    if visible is None:
        scores = np.einsum("ij,ijk->k", patch, _MASK)
    else:
        # A partially covered rim should still span several quadrants.
        rim = (patch > 40) & (_radius >= 5.5) & (_radius <= 8)
        counts = np.bincount(
            ((_dx[rim] >= 0).astype(int) + 2 * (_dy[rim] >= 0)), minlength=4
        )
        if np.count_nonzero(counts >= 4) < 3:
            return None
        valid = np.roll(visible, (10 - row, 10 - col), axis=(0, 1))
        support = np.einsum("ij,ijk->k", valid, _MASK)
        scores = np.einsum("ij,ijk->k", patch * valid, _MASK) / support.clip(0.5)
    best = scores.argmax()
    other = (_DIRECTIONS * _DIRECTIONS[best].conjugate()).real < 0.8
    margin = scores[best] - scores[other].max()
    return float((best * 5 + 270) % 360 - 180), float(margin)
