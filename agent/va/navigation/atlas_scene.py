"""One visual network and one player tracker across all spatial memories."""

import numpy as np
import torch
from .scene import ScenePolicy
from .arrival import ArrivalEvidence
from .atlas_planner import AtlasPlanner
from .player import CenteredPlayer, PlayerLocator


class AtlasScenePolicy(ScenePolicy):
    def __init__(self, path, data):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        centered = data.get("player_locator") == "centered_rotation_v1"
        if centered and data.get("perception") != "raw_root_v2":
            raise ValueError("Centered rotation requires raw landmark registration")
        player = CenteredPlayer() if centered else PlayerLocator(
            path / "player.pt",
            self.device,
            True,
            True,
            fuse_orientation=data.get("fuse_orientation") is True,
            refine_bearing_crop=data.get("refine_bearing_crop") is True,
            arrow_weight=data.get("arrow_weight", 0.0),
            center_prior_cells=data.get("center_prior_cells", 0.0),
        )
        self.encoder = torch.jit.load(
            str(path / "visual.pt"), map_location=self.device
        ).eval()
        self.actor = self.review = None
        self.arrival_without_route = data.get("arrival_without_route") is True
        self.banks = {}
        resources = {}
        for i, names in enumerate(data["atlases"]):

            def load(name):
                with np.load(path / f"{i}_{name}.npz", allow_pickle=False) as archive:
                    return dict(archive)

            resources[i] = dict(
                atlas=load("landmarks"),
                terrain=load("terrain"),
                centers={n: data["centers"][n] for n in names},
            )
            m, r = load("memory"), load("review")
            counts = np.bincount(m["labels"], minlength=len(names))
            if len(counts) != len(names) or not counts.all():
                raise ValueError("Incomplete spatial memory")
            indices = torch.tensor(
                [data["classes"].index(n) for n in names], device=self.device
            )
            self.banks[i] = (
                names,
                indices,
                m["xy"],
                m["offsets"],
                m["labels"],
                counts,
                ArrivalEvidence(r["xy"], r["labels"], len(names)),
            )
        self.nav = AtlasPlanner(resources, player)
        side = data.get("feature_side", 384)
        if type(side) is not int or not 128 <= side <= 384:
            raise ValueError("Invalid minimap feature resolution")
        self.nav.index.feature_side = side
        limit = data.get("channel_spread_limit", 25)
        if type(limit) is not int or not 1 <= limit <= 256:
            raise ValueError("Invalid minimap channel spread limit")
        retry_limit = data.get("retry_channel_spread_limit", limit)
        if type(retry_limit) is not int or not 1 <= retry_limit <= 256:
            raise ValueError("Invalid retry channel spread limit")
        self.nav.index.retry_channel_spread_limit = retry_limit
        for reference in self.nav.index.references.values():
            reference.channel_spread_limit = limit
        if "perception" in data:
            from .perception import BatchedLandmarks, LandmarkMatcher, Perception

            if data["perception"] not in ("segmented_root_v1", "raw_root_v2"):
                raise ValueError("Unsupported minimap perception format")
            if not centered:
                player.perception = Perception(
                    path, self.device, data["bearing_threshold"], raw=data["perception"] == "raw_root_v2"
                )
            for reference in self.nav.index.references.values():
                reference.matcher = LandmarkMatcher(reference)
            if data.get("batch_landmarks") is True and self.device == "cuda":
                self.nav.index.batched = BatchedLandmarks(
                    self.nav.index.references.values(), self.device
                )
        memory = data.get("recovery_memory", 1)
        if not isinstance(memory, int) or memory < 1:
            raise ValueError("Invalid recovery memory length")
        for graph in self.nav.graphs.values():
            graph.recovery_memory = memory
        with torch.inference_mode():
            # Trigger TorchScript profiling and optimized graphs before live capture.
            scene = torch.zeros((1, 216, 384, 3), dtype=torch.uint8, device=self.device)
            mini = torch.zeros((1, 384, 384, 3), dtype=torch.uint8, device=self.device)
            for _ in range(3):
                y = self.encoder(scene)
                if not centered:
                    player.model(mini)
            if self.device == "cuda":
                torch.cuda.synchronize()
            if y.shape != (1, len(data["classes"])):
                raise ValueError("Visual vocabulary mismatch")
        self.reset()

    def select_memory(self):
        (
            self.classes,
            self.indices,
            self.xy,
            self.offsets,
            self.labels,
            self.counts,
            self.review,
        ) = self.banks[self.nav.active]
