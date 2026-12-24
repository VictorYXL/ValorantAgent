"""Only input packing and output labels. No task state or execution sequence."""

import cv2
import numpy as np

ACTIONS = ("B", "click", "wait", "done", "move", "move", "move")


def pack(frames):
    """Three previous keyframes, visual change and the newest RGB view."""
    a, b, c, prev, current = frames
    top = np.hstack(
        [
            cv2.resize(f, (w, 72), interpolation=cv2.INTER_AREA)
            for f, w in zip((a, b, c), (85, 85, 86))
        ]
    )
    change = cv2.convertScaleAbs(cv2.absdiff(current, prev), alpha=4)
    lower = np.hstack(
        [
            cv2.resize(f, (128, 72), interpolation=cv2.INTER_AREA)
            for f in (change, current)
        ]
    )
    return np.vstack([top, lower])


def channels(n):
    # Label positions in the existing 12 sigmoid outputs, by goal-list length.
    if n not in (1, 2, 3):
        raise ValueError("Expected 1–3 goals")
    start = 6 + n * (n - 1) // 2
    return [0, 1, 2, 2 + n, *range(start, start + n)]


def decode_chunk(chunk):
    """Decode one new step. An inactive predicted horizon signals completion."""
    if chunk.shape != (12, 4) or not np.isfinite(chunk).all():
        raise ValueError("Invalid action sequence")
    pressed = chunk[:, :2] > 0.5
    moving = np.linalg.norm(chunk[:, 2:], axis=1) > 24.0
    parts = []
    if moving[0]:
        parts.append(dict(op="move", delta=chunk[0, 2:].tolist()))
    for index in np.flatnonzero(pressed[0]):
        parts.append(dict(op=("B", "click")[index]))
    active = pressed.any() or moving.any()
    op = "step" if parts else ("wait" if active else "done")
    return dict(op=op, parts=parts, raw=chunk.tolist())


def pack_feedback(events, previous, current):
    """Frame difference, current RGB and three most recent executed input types."""
    pair = np.hstack(
        [
            cv2.resize(im, (128, 72), interpolation=cv2.INTER_AREA)
            for im in (
                cv2.convertScaleAbs(cv2.absdiff(previous, current), alpha=3),
                current,
            )
        ]
    )
    strip = np.zeros((72, 256, 3), np.uint8)
    for i, kind in enumerate(reversed(events[-3:])):
        strip[:, (2 - i) * 85 : (3 - i) * 85] = {
            "B": (255, 60, 60),
            "click": (40, 210, 255),
        }[kind]
    return np.vstack([strip, pair])


def decode_waypoints(chunk):
    """Six steps. Each has independently learned button, pointer and end flags."""
    if chunk.shape != (12, 4) or not np.isfinite(chunk).all():
        raise ValueError("Invalid action sequence")
    parts = []
    if chunk[6, 1] > 0.5:
        return dict(op="done", parts=[], raw=chunk.tolist())
    if chunk[6, 0] > 0.5:
        parts.append(
            dict(op="move", point=(chunk[0, 2:] + np.array([480.0, 270.0])).tolist())
        )
    for index in np.flatnonzero(chunk[0, :2] > 0.5):
        parts.append(dict(op=("B", "click")[index]))
    return dict(op="step" if parts else "wait", parts=parts, raw=chunk.tolist())
