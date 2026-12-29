"""Shared visual policy with task-specific observation and action formats."""

from dataclasses import replace
import json
import numpy as np
import torch
from agent.va.navigation import Predictor as Navigation
from agent.execution.control_protocol import KEYS
from utils.va_protocol import decode_waypoints


class Predictor(Navigation):
    def __init__(self, package):
        goals = {
            k: row
            for (k, row), task in zip(package.goals.items(), package.choices)
            if task["task_id"] == "move_to"
        }
        super().__init__(replace(package, goals=goals, sequences=()))
        self.package = package
        config = json.loads((package.path / "navigation.json").read_text("utf8"))
        self.depth = None
        if config.get("arrival_depth"):
            self.depth = torch.jit.load(
                str(package.path / "depth.pt"), map_location="cpu"
            ).eval()
        self.motion = None
        decoder = config.get("motion_decoder")
        if decoder is not None:
            if decoder != "gru_v1" or config.get("motion_history") != 4:
                raise ValueError("Unsupported motion decoder")
            self.motion = torch.jit.load(
                str(package.path / "motion.pt"), map_location="cpu"
            ).eval()
            for graph in self.model.nav.graphs.values():
                graph.wide = None
        frames = config.get("arrival_frames", 2)
        if frames not in (2, 3, 6):
            raise ValueError("Unsupported arrival history length")
        self.heading_frames = frames if config.get("arrival_heading") else 0
        self.history_size = 6 * (frames - 2)
        self.temporal = config.get("motion_history") == 4
        self.reset()
        self.device = self.model.device
        self.policy = torch.jit.load(
            str(package.path / "policy.pt"), map_location=self.device
        ).eval()
        self.visual_navigation = getattr(self.policy, "navigate_visual", None)
        if (self.visual_navigation is not None) != (config.get("visual_arrival") is True):
            raise ValueError("Visual arrival policy mismatch")
        self.fast_navigation = getattr(self.policy, "navigate", None)
        for _ in range(2):
            self.infer(
                np.zeros((144, 256, 3), np.uint8),
                next(iter(goals.values())),
                [0.0] * 16,
                np.zeros((384, 384, 3), np.uint8) if self.visual_navigation is not None else None,
            )

        # navigate_visual has its own graph. Warm forward separately so its
        # profiling and compilation finish before the first live observation.
        if self.visual_navigation is not None:
            for _ in range(2):
                self.infer(
                    np.zeros((144, 256, 3), np.uint8),
                    next(iter(goals.values())),
                    [0.0] * 16,
                )

        # The context-only entry point has a separate TorchScript graph.
        if self.fast_navigation is not None:
            for _ in range(3):
                self.infer(None, next(iter(goals.values())), [0.0] * 16)

    def reset(self):
        super().reset()
        self.region_entry = None
        self.motion_state = None
        self.heading_history = [0.0] * self.heading_frames
        self.older_evidence = [0.0] * self.history_size
        self.previous_action = [0.0] * 4

    @torch.inference_mode()
    def motion_keys(self, near, far, yaw):
        pose = self.model.nav.pose
        position = complex(pose.x, pose.y)
        if self.motion_state is None:
            action = displacement = 0j
            hidden = torch.zeros(1, 48)
        else:
            previous, axis, action, hidden = self.motion_state
            displacement = (position - previous) / axis / 6
        obs = [action.real, action.imag, displacement.real, displacement.imag]
        context = [
            np.cos(near),
            np.sin(near),
            np.cos(far),
            np.sin(far),
        ] + self.previous_action
        logits, hidden = self.motion(
            torch.tensor([obs], dtype=torch.float32),
            torch.tensor([context], dtype=torch.float32),
            hidden,
        )
        index = int(logits.argmax())
        # Express feedback in the previous route frame used during training.
        axis = -1j * np.exp(1j * (np.deg2rad(pose.heading_deg) + near))
        action = np.exp(1j * (index * np.pi / 4 + np.deg2rad(yaw / 2) - near))
        self.motion_state = position, axis, action, hidden
        return list(("W", "WD", "D", "SD", "S", "AS", "A", "WA")[index])

    def is_navigation(self, row):
        return tuple(row) in self.goals

    @torch.inference_mode()
    def infer(self, rgb, ids, context, minimap=None):
        if self.temporal:
            context = context + self.previous_action
        if self.history_size:
            context = context + self.older_evidence
        if self.heading_frames:
            context = context + self.heading_history
        c = torch.tensor([context], dtype=torch.float32, device=self.device)
        if rgb is None:
            values = self.fast_navigation(c)[0].float().cpu().numpy()
            if values.shape != (6,):
                raise ValueError("Invalid navigation output")
            y = np.zeros(11, dtype=np.float32)
            y[3], y[6:] = values[0], values[1:]
        else:
            image = (
                torch.from_numpy(rgb)
                .permute(2, 0, 1)
                .contiguous()[None]
                .to(self.device)
            )
            g = torch.tensor([ids], device=self.device)
            if self.visual_navigation is not None and minimap is not None:
                mini = torch.from_numpy(minimap).unsqueeze(0).to(self.device)
                output = self.visual_navigation(image, g, c, mini)
            else:
                output = self.policy(image, g, c)
            y = output[0].float().cpu().numpy()
        if y.shape != (11,) or not np.isfinite(y).all():
            raise ValueError("Invalid unified output")
        return y

    def __call__(self, rgb, goal, *, minimap_bgr=None, stamp=None):
        rows = goal if isinstance(goal[0], list) else [goal]
        ids = self.package.encode_group(rows)
        if not self.is_navigation(ids):
            self.reset()
            y = self.infer(rgb, ids, [0.0] * 16)
            chunk = np.zeros((12, 4), np.float32)
            chunk[0, :2] = y[:2] > 0
            chunk[6, :2] = y[2:4] > 0
            chunk[0, 2:] = y[4:6] * 256
            return decode_waypoints(chunk)
        region = self.goals[tuple(ids)]
        if (
            self.model.goal != region
            or self.model.stamp is None
            or not 0 < stamp - self.model.stamp <= 0.35
        ):
            self.region_entry = None
            self.motion_state = None
            self.previous_action = [0.0] * 4
            self.heading_history = [0.0] * self.heading_frames
            self.older_evidence = [0.0] * self.history_size
        out = self.model.predict(minimap_bgr, stamp, self.goals[tuple(ids)], rgb)
        plan = out["plan"]
        pair = out.pop("evidence", None)
        done, keys, yaw = False, [], 0.0
        if pair:
            # A registered pose can supply arrival evidence without a usable route.
            near, far = (
                np.deg2rad([plan["turn_deg"], plan["look_deg"]]) if plan else (0.0, 0.0)
            )
            ctx = [np.cos(near), np.sin(near), np.cos(far), np.sin(far)] + pair
            if self.heading_frames:
                self.heading_history = [
                    float(bool(plan) and plan["heading_valid"])
                ] + self.heading_history[:-1]
            policy_rgb = None
            if self.fast_navigation is None:
                x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float()
                small = torch.nn.functional.interpolate(x, (144, 256), mode="area")
                policy_rgb = small[0].byte().permute(1, 2, 0).numpy()
            if self.visual_navigation is not None:
                y = self.infer(policy_rgb, ids, ctx, minimap_bgr)
            else:
                y = self.infer(policy_rgb, ids, ctx)
            done = bool(y[3] > 0)
            if not done:
                self.region_entry = None
            if done and self.depth is not None and plan:
                pose = self.model.nav.pose
                position = complex(pose.x, pose.y)
                if self.region_entry is None:
                    self.region_entry = position, plan["distance_px"]
                origin, distance = self.region_entry
                done = bool(self.depth(
                    torch.tensor(abs(position - origin)), torch.tensor(float(distance))
                ) >= 0)
            if plan and not done and plan.get("heading_valid", True):
                yaw = float(np.clip(y[10], -1, 1) * 10.32)
                keys = (
                    self.motion_keys(near, far, yaw)
                    if self.motion is not None
                    else [key for key, logit in zip("WASD", y[6:10]) if logit > 0]
                )
        if done or not pair:
            self.region_entry = None
        if not keys:
            self.motion_state = None
        self.previous_action = [0.0] * 4
        if pair and not done:
            self.older_evidence = (pair[6:] + self.older_evidence)[: self.history_size]
        else:
            self.heading_history = [0.0] * self.heading_frames
            self.older_evidence = [0.0] * self.history_size
        if self.temporal and keys:
            angle = (
                np.arctan2(
                    int("D" in keys) - int("A" in keys),
                    int("W" in keys) - int("S" in keys),
                )
                - yaw / 10.32 * 0.09
            )
            self.previous_action = [np.cos(angle), np.sin(angle), yaw / 10.32, 1.0]
        out.update(keys=keys, yaw=yaw, done=done)
        delta = [round(yaw / 0.07), 0]
        return dict(
            op="done" if done else "controls",
            parts=[] if done else [dict(op="controls", keys=keys, delta=delta)],
            raw=[int(k in keys) for k in KEYS] + [int(done)] + delta,
            navigation=out,
        )
