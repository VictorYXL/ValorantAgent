"""Data contract shared by recurrent control packages and the console."""

import math
import os
import re
from dataclasses import dataclass

from agent.execution.actions import KEY_NAMES
from utils import joint_goals, trial_goals


def positive(value, name):
    if type(value) not in (int, float) or not 0 < value < math.inf:
        raise ValueError(f"Expected positive finite {name}")
    return float(value)


@dataclass(frozen=True)
class RecurrentConfig:
    keys: tuple[str, ...]
    frame_size: tuple[int, int]
    step_ms: int
    hidden_size: int
    mouse_scale: float
    sensitivity: float
    shadow_only: bool
    goal_version: str = trial_goals.VERSION

    @classmethod
    def parse(cls, config):
        if config.get("goal_version") not in (trial_goals.VERSION, joint_goals.VERSION):
            raise ValueError("Unsupported recurrent goal vocabulary")
        digest = config.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Expected the SHA256 digest of policy.pt")
        keys = config.get("keys")
        if (
            not isinstance(keys, list)
            or not keys
            or any(not isinstance(k, str) or k not in KEY_NAMES for k in keys)
            or len(set(keys)) != len(keys)
        ):
            raise ValueError("Expected a list of unique supported control keys")
        size = config.get("frame_size")
        if (
            not isinstance(size, list)
            or len(size) != 2
            or any(type(n) is not int or n <= 0 or n > 4096 for n in size)
        ):
            raise ValueError("Expected frame width and height")
        step = config.get("step_ms")
        if type(step) is not int or not 0 < step <= 1000:
            raise ValueError("Invalid control period")
        hidden = config.get("hidden_size")
        if type(hidden) is not int or not 0 < hidden <= 65536:
            raise ValueError("Invalid recurrent state size")
        shadow_only = config.get("shadow_only", True)
        if type(shadow_only) is not bool:
            raise ValueError("Expected a boolean shadow_only")
        return cls(
            tuple(keys),
            tuple(size),
            step,
            hidden,
            positive(config.get("mouse_scale"), "mouse_scale"),
            positive(config.get("sensitivity"), "sensitivity"),
            shadow_only,
            config["goal_version"],
        )

    @property
    def offline_only(self):
        # Keep previously passive installations from accidentally driving hardware.
        return self.shadow_only or os.getenv("VA_SHADOW", "0") != "0"

    @property
    def effective_sensitivity(self):
        raw = os.getenv("VA_MOUSE_SENSITIVITY")
        if raw is None:
            return self.sensitivity
        return positive(float(raw), "VA_MOUSE_SENSITIVITY")
