"""Fixed-rate held keys, completion and relative pointer deltas."""

import time
from collections import deque
import numpy as np
import torch

from .actions import KEY_NAMES

KEYS = ("W", "A", "S", "D", "Space", "Shift", "Ctrl", "B")


class Predictor:
    def __init__(self, package, policy):
        self.package = package
        self.policy = policy
        self.frames = deque(maxlen=6)

    def reset(self):
        self.frames.clear()

    def __call__(self, rgb, goal):
        row = self.package.encode_group([goal])
        if not self.frames:
            self.frames.extend([rgb] * 5)
        self.frames.append(rgb)
        with torch.inference_mode(), torch.jit.optimized_execution(False):
            x = (
                torch.from_numpy(np.stack(self.frames))
                .permute(0, 3, 1, 2)[None]
                .to("cuda" if torch.cuda.is_available() else "cpu")
            )
            result = (
                self.policy(x, torch.tensor([row], device=x.device))
                .float()
                .cpu()
                .numpy()
            )
        if result.shape != (1, 11) or not np.isfinite(result).all():
            raise ValueError("Invalid controls")
        a = result[0]
        if np.any((a[:9] < 0) | (a[:9] > 1)):
            raise ValueError("Invalid probability")
        done = a[8] >= 0.5
        part = dict(
            op="controls",
            keys=[k for k, v in zip(KEYS, a) if v >= 0.5],
            delta=np.rint(a[9:]).tolist(),
        )
        return dict(
            op="done" if done else "controls",
            parts=[] if done else [part],
            raw=a.tolist(),
        )


def dispatch(pico, held, action, check, *, keys_only=False, period=0.1):
    desired = set(action["keys"])
    dx, dy = map(int, action["delta"])
    if not desired.issubset(KEY_NAMES) or max(abs(dx), abs(dy)) > 1024:
        raise ValueError("Control value outside bounds")
    # Keep firmware's idle release armed. Only a fresh, guarded observation
    # may renew an unchanged hold, never an independent timer.
    if desired and desired == held and not (dx or dy):
        check()
        pico.request(pico.protocol.encode_ping(), b"PONG")
        action["hold_ack"] = True
    for key in sorted(held - desired):
        check()
        pico.send_key(key, False)
        held.remove(key)
    for key in sorted(desired - held):
        check()
        pico.send_key(key, True)
        held.add(key)
    if keys_only:
        return
    # Reserve a quarter of each prediction interval for feedback and device latency.
    steps = min(5, max(abs(dx), abs(dy)))
    start = time.monotonic()
    last = (0, 0)
    for i in range(1, steps + 1):
        deadline = start + (i - 1) * (0.75 * period) / steps
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        check()
        point = (round(dx * i / steps), round(dy * i / steps))
        pico.request(
            pico.protocol.encode_mouse_move(point[0] - last[0], point[1] - last[1])
        )
        last = point
