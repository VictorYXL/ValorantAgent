import numpy as np
import torch
from .dualspatial import Spatial
from .smooth_step import SmoothStep


class ScenePolicy:
    def __init__(self, path, atlas, data, terrain):
        self.nav = Spatial(atlas, data["centers"], terrain)
        self.nav.visible_lookahead = data.get("lookahead") == "visible_v1"
        if (path / "outline.npz").is_file():
            from .outline import Outline

            self.nav.outline = Outline(self.nav.locator, path / "outline.npz")
        self.actor = (
            None if data.get("external_actor") else SmoothStep(path / "policy.pt")
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if data.get("player_locator") == "heatmap_v1":
            from .player import PlayerLocator

            self.nav.player = PlayerLocator(
                path / "player.pt",
                self.device,
                log_motion=data.get("motion_prior") == "log_v1",
                use_arrow=data.get("heading_source") == "arrow_v1",
            )
        self.encoder = torch.jit.load(
            str(path / "visual.pt"), map_location=self.device
        ).eval()
        self.classes = data["classes"]
        with np.load(path / "memory.npz", allow_pickle=False) as m:
            self.xy, self.offsets, self.labels = m["xy"], m["offsets"], m["labels"]
        self.review = None
        if (path / "review.npz").is_file():
            from .arrival import ArrivalReview

            with np.load(path / "review.npz", allow_pickle=False) as m:
                self.review = ArrivalReview(m["xy"], m["labels"], len(self.classes))
        self.arrival = None
        if self.actor is None:
            from .arrival import ArrivalEvidence

            self.review = ArrivalEvidence(
                self.review.xy, self.review.labels, len(self.classes)
            )
        elif data.get("arrival_model") == "relative_v1":
            from .arrival import LearnedArrival

            self.arrival = LearnedArrival(
                self.review.xy,
                self.review.labels,
                len(self.classes),
                path / "arrival.npz",
            )
            self.review = self.arrival
        self.counts = np.bincount(self.labels, minlength=len(self.classes))
        if not self.counts.all():
            raise ValueError("Incomplete spatial memory")
        with torch.inference_mode():
            for _ in range(2):
                self.encoder(
                    torch.zeros((1, 216, 384, 3), dtype=torch.uint8, device=self.device)
                )
                if self.actor is not None:
                    self.actor.net(torch.zeros((1, 8)))
        self.reset()

    def reset(self):
        self.nav.reset()
        if self.actor is not None:
            self.actor.reset()
        self.stamp = self.goal = None
        self.hits = 0
        if self.review is not None:
            self.review.reset()
        self.last_pixels = None

    @torch.inference_mode()
    def predict(self, mini, stamp, goal, rgb):
        if goal != self.goal:
            self.reset()
        elif self.stamp is not None and stamp - self.stamp > 0.35:
            previous = self.last_pixels
            self.reset()
            self.last_pixels = previous
        blank = dict(plan=None, score=0.0, done=False, keys=[], yaw=0.0)
        if (
            not np.isfinite(stamp)
            or (self.stamp is not None and stamp <= self.stamp)
            or getattr(mini, "shape", None) != (384, 384, 3)
            or getattr(rgb, "shape", None) != (216, 384, 3)
        ):
            self.reset()
            return blank
        self.goal, self.stamp = goal, stamp
        if self.last_pixels is not None:
            old_rgb, old_mini, since = self.last_pixels
            if np.array_equal(rgb, old_rgb) and np.array_equal(mini, old_mini):
                if stamp - since >= 0.35:
                    if self.actor is not None:
                        self.actor.reset()
                    self.nav.reset()
                    self.hits = 0
                    if self.review is not None:
                        self.review.reset()
                    return dict(blank, frozen=True)
            else:
                self.last_pixels = None
        if self.last_pixels is None:
            self.last_pixels = (rgb.copy(), mini.copy(), stamp)
        image = mini.copy()
        image[:56] = 0
        allow_unrouted = getattr(self, "arrival_without_route", False)
        if allow_unrouted:
            previous, previous_stamp, bank = (
                self.nav.pose,
                self.nav.stamp,
                self.nav.active,
            )
        plan = self.nav.observe(image, stamp, goal)
        supported = False
        if (
            plan is None
            and allow_unrouted
            and previous is not None
            and bank == self.nav.active
        ):
            current = self.nav.pose
            dt = stamp - previous_stamp
            # Reject isolated pose jumps and extrapolation beyond the memory bank.
            # Use twice the tracker motion scale and one local evidence bandwidth.
            if (
                current is not None
                and 0 < dt <= 0.35
                and np.hypot(current.x - previous.x, current.y - previous.y)
                <= 2 * 85 * dt
            ):
                xy = self.banks[bank][2]
                supported = np.any(((xy - [current.x, current.y]) ** 2).sum(1) <= 15**2)
        if plan is None and not supported:
            self.hits = 0
            if self.review is not None:
                self.review.reset()
            if self.actor is not None:
                self.actor.reset()
            return blank
        if hasattr(self, "banks"):
            self.select_memory()
        pose = self.nav.pose
        p = getattr(getattr(self.nav, "player", None), "memory_pose", None) or pose
        sq = ((self.xy - [p.x, p.y]) ** 2).sum(1)
        nearest = np.minimum.reduceat(sq, self.offsets)
        density = (
            np.bincount(self.labels, weights=np.exp(-nearest / (2 * 35**2)))
            / self.counts
        )
        spatial = density / max(density.sum(), 1e-8)
        logits = self.encoder(torch.from_numpy(rgb[None]).to(self.device))[0]
        logits = (
            logits[self.indices]
            if hasattr(self, "indices")
            else logits[: len(self.classes)]
        )
        visual = logits.softmax(0).cpu().numpy()
        fused = (spatial + 0.005) * (visual + 0.005) ** 0.1
        k = self.classes.index(goal)
        hit = spatial.sum() > 0 and spatial.argmax() == k and fused.argmax() == k
        self.hits = self.hits + 1 if hit else 0
        done = self.hits >= 2
        if self.actor is None:
            pair = self.review.evidence([p.x, p.y], visual, k, spatial)
            return dict(
                plan=plan,
                evidence=pair,
                score=float(fused[k] / fused.sum()),
                spatial=float(spatial[k]),
                visual=float(visual[k]),
                pose=[float(pose.x), float(pose.y)],
            )
        if self.arrival is not None:
            done = self.arrival.step([p.x, p.y], visual, k, spatial)
        elif self.review is not None:
            done = self.review.step([p.x, p.y], visual, k, done)
        return dict(
            plan=plan,
            score=float(fused[k] / fused.sum()),
            done=done,
            spatial=float(spatial[k]),
            visual=float(visual[k]),
            pose=[float(pose.x), float(pose.y)],
            **self.actor.step(None if done else plan),
        )
