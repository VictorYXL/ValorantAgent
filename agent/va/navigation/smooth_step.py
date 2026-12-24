"""Offline, stateful one-step inference for full-speed direction and yaw."""

import math
from pathlib import Path
import torch


class SmoothStep:
    """One instance per stream. Call reset() on a new independent instruction."""

    keys = ("W", "WD", "D", "SD", "S", "SA", "A", "WA")

    def __init__(self, weights=None):
        weights = (
            Path(weights)
            if weights is not None
            else Path(__file__).with_name("mild_165.pt")
        )
        self.net = torch.jit.load(str(weights), map_location="cpu").eval()
        self.reset()

    def reset(self):
        self.state = (0.0, 0.0, 0.0, 0.0)

    @torch.inference_mode()
    def step(self, plan):
        """Use relative turn_deg (near) and look_deg (far). No arrival prediction."""
        if plan is None:
            self.reset()
            return dict(keys=[], yaw=0.0)
        near, far = (
            math.radians(float(plan[name])) for name in ("turn_deg", "look_deg")
        )
        if not (math.isfinite(near) and math.isfinite(far)):
            self.reset()
            raise ValueError("Nonfinite relative directions")
        x = torch.tensor(
            [
                [
                    math.cos(near),
                    math.sin(near),
                    math.cos(far),
                    math.sin(far),
                    *self.state,
                ]
            ],
            dtype=torch.float32,
        )
        y = self.net(x)[0]
        if y.numel() != 10 or not torch.isfinite(y).all():
            self.reset()
            raise ValueError("Invalid action model output")
        k = int(y[:8].argmax())
        u = float(y[8].clamp(-1.0, 1.0)) * 0.18
        previous = k * math.pi / 4 - u / 2
        self.state = (math.cos(previous), math.sin(previous), u / 0.18, 1.0)
        return dict(keys=list(self.keys[k]), yaw=math.degrees(u))
