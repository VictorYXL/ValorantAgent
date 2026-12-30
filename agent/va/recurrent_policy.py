"""Decode recurrent visual action proposals without task-specific execution logic."""

import hashlib

import numpy as np
import torch


class Predictor:
    def __init__(self, package, policy, device):
        self.package = package
        self.policy = policy
        self.device = device
        spec = package.recurrent
        self.scene_size = spec.frame_size
        self.period = spec.step_ms / 1000
        self.keys = spec.keys
        self.hidden_size = spec.hidden_size
        self.sensitivity = spec.effective_sensitivity
        self.mouse_scale = spec.mouse_scale
        self.reset()

    def reset(self):
        self.goal = None
        self.previous = torch.zeros(
            1, len(self.keys) + 2, device=self.device, dtype=torch.float32
        )
        self.state = torch.zeros(
            1, 1, self.hidden_size, device=self.device, dtype=torch.float32
        )

    @torch.inference_mode()
    def __call__(self, rgb, goal):
        width, height = self.scene_size
        if rgb.dtype != np.uint8 or rgb.shape != (height, width, 3):
            raise ValueError("Unexpected RGB observation")
        if not isinstance(goal, list) or any(type(v) is not int for v in goal):
            raise ValueError("Expected a single integer goal vector")
        if self.goal != goal:
            self.package.goal_codec.decode(goal)
            self.package.encode_group([goal])
            self.reset()
            self.goal = list(goal)
            self.ids = torch.tensor([goal], device=self.device, dtype=torch.long)
        image = torch.from_numpy(np.ascontiguousarray(rgb)).unsqueeze(0).to(self.device)
        with torch.jit.optimized_execution(False):
            raw, state = self.policy(image, self.ids, self.previous, self.state)
        n = len(self.keys)
        if (
            raw.shape != (1, n + 5)
            or state.shape != (1, 1, self.hidden_size)
            or raw.dtype != torch.float32
            or state.dtype != torch.float32
            or not (torch.isfinite(raw).all() & torch.isfinite(state).all()).item()
        ):
            raise ValueError("Invalid recurrent action or state")
        a = raw[0].cpu().numpy()
        status = ("controls", "done", "failed")[a[-3:].argmax()]
        if status != "controls":
            self.reset()
            return dict(op=status, parts=[], raw=a.tolist())

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            delta = np.rint(
                np.sinh(a[n : n + 2].astype(np.float64))
                * self.mouse_scale
                / self.sensitivity
            )
        if not np.isfinite(delta).all() or np.max(np.abs(delta)) > 1024:
            raise ValueError("Mouse output outside bounds")
        part = dict(
            op="controls",
            keys=[k for k, value in zip(self.keys, a[:n]) if value > 0],
            delta=delta.astype(int).tolist(),
        )
        self.previous = torch.cat(((raw[:, :n] > 0).float(), raw[:, n : n + 2]), dim=1)
        self.state = state
        return dict(op=status, parts=[part], raw=a.tolist())


def load(package):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = package.path / "policy.pt"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != package.expected:
            raise ValueError("Model checksum mismatch")
        stream.seek(0)
        policy = torch.jit.load(stream, map_location=device).eval()
    predict = Predictor(package, policy, device)
    width, height = predict.scene_size
    predict(
        np.zeros((height, width, 3), dtype=np.uint8), next(iter(package.goals.values()))
    )
    predict.reset()
    return predict
