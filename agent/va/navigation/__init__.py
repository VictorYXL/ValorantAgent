import os
import numpy as np
import json
import time
import cv2
import torch
from agent.execution.control_protocol import KEYS
from .navigation_policy import NavigationPolicy


class Predictor:
    wants_minimap = True
    wants_capture_stamp = True

    def __init__(self, package):
        self.package = package
        path = package.path
        data = json.loads((path / "navigation.json").read_text("utf-8"))
        self.continuous_motion = data.get("continuous_motion") is True
        if data.get("mode") == "atlas_scene_v1":
            atlas = None
        elif (path / "landmarks.npz").is_file():
            with np.load(path / "landmarks.npz", allow_pickle=False) as archive:
                atlas = dict(archive)
        else:
            atlas = cv2.imread(str(path / "atlas.png"), cv2.IMREAD_UNCHANGED)
        self.goals = {}
        for row, task in zip(package.goals.values(), package.choices):
            if task["task_id"] != "move_to":
                raise ValueError("Expected move_to for navigation")
            region = task["params"]["region_id"]
            if region not in data["centers"]:
                raise ValueError("Missing destination")
            self.goals[tuple(row)] = region
        if data.get("mode") == "atlas_scene_v1":
            from .atlas_scene import AtlasScenePolicy

            self.model = AtlasScenePolicy(path, data)
            self.scene = True
            self.scene_size = (384, 216)
            nav = self.model.nav
            nav.index.parallel_features = os.getenv("VA_PARALLEL_FEATURES") == "1"
            nav.temporal_registration = os.getenv("VA_TEMPORAL_REGISTRATION") == "1"
            nav.player.masked_bearing = os.getenv("VA_MASKED_BEARING") == "1"
            self.components = dict(
                review=True,
                arrival=False,
                outline=False,
                parallel_features=nav.index.parallel_features,
                temporal_registration=nav.temporal_registration,
                masked_bearing=nav.player.masked_bearing,
                fuse_orientation=nav.player.orientation is not None,
            )
            return
        with np.load(path / "terrain.npz", allow_pickle=False) as archive:
            terrain = dict(archive)
        self.scene = data.get("mode") == "spatial_scene_v1"
        if self.scene:
            from .scene import ScenePolicy

            self.model = ScenePolicy(path, atlas, data, terrain)
            self.components = {}
            for resource, owner, attribute in (
                ("arrival.npz", self.model, "arrival"),
                ("review.npz", self.model, "review"),
                ("outline.npz", self.model.nav, "outline"),
            ):
                loaded = getattr(owner, attribute, None) is not None
                if loaded != (path / resource).is_file():
                    raise RuntimeError(f"Navigation asset mismatch ({resource})")
                self.components[attribute] = loaded
            self.scene_size = (384, 216)
            return
        self.model = NavigationPolicy(
            atlas,
            data["centers"],
            data["vocab"],
            torch.jit.load(str(path / "hud_reader.pt"), map_location="cpu"),
            torch.jit.load(str(path / "policy.pt"), map_location="cpu"),
            terrain,
        )

        # Compile both TorchScript paths before the first capture deadline.
        with torch.inference_mode():
            for _ in range(2):
                self.model.reader(torch.zeros((1, 36, 248), dtype=torch.uint8))
                self.model.actor(torch.zeros((1, 4)))

    def reset(self):
        self.model.reset()

    def __call__(self, rgb, goal, *, minimap_bgr, stamp=None):
        region = self.goals[tuple(self.package.encode_group([goal]))]
        args = (minimap_bgr, time.monotonic() if stamp is None else stamp, region)
        out = (
            self.model.predict(*args, rgb) if self.scene else self.model.predict(*args)
        )
        keys = out["keys"]
        delta = [
            round(out["yaw"] / 0.07),
            0,
        ]  # experimental calibration at sensitivity 1
        part = dict(op="controls", keys=keys, delta=delta)
        done = out["done"]
        return dict(
            op="done" if done else "controls",
            parts=[] if done else [part],
            raw=[int(k in keys) for k in KEYS] + [int(done)] + delta,
            navigation=out,
        )
