"""Shared player tracking and routing over registered terrain data."""

from .minimap_pose import propagate
from .atlas_index import AtlasIndex
from .dualspatial import Spatial


class AtlasPlanner:
    def __init__(self, resources, player):
        self.index = AtlasIndex({key: item["atlas"] for key, item in resources.items()})
        self.temporal_registration = False
        self.player = player
        self.graphs = {}
        for key, item in resources.items():
            graph = Spatial(item["atlas"], item["centers"], item["terrain"])
            graph.player = player
            graph.visible_lookahead = True
            self.graphs[key] = graph
        self.reset()

    def reset(self):
        if getattr(self, "active", None) is not None:
            self.graphs[self.active].reset()
        self.index.retry_hint = False
        self.registration = None
        self.observation_log = None
        self.pending_obstacles = None
        self.active = self.pose = self.stamp = self.goal = None
        self.player.reset()

    def observe(self, image, stamp, goal):
        if (
            goal != self.goal
            or self.stamp is None
            or not 0 < stamp - self.stamp <= 0.35
        ):
            self.index.retry_hint = False
        geometry = image
        if image is not None and self.player.perception is not None:
            geometry = self.player.perception.geometry(image)
        match = self.index.locate(geometry)
        propagated = False
        origin = stamp
        if (
            self.temporal_registration
            and match is None
            and image is not None
            and not self.index.ambiguous
            and self.registration is not None
            and goal == self.goal
            and 0 < stamp - self.stamp <= 0.35
        ):
            previous, frame, origin = self.registration
            if 0 < stamp - origin <= 1.5:
                anchor = propagate(
                    self.index.references[self.active], previous, frame, image
                )
                if anchor is not None:
                    match = self.active, anchor
                    propagated = True
        if match is None:
            # Preserve only spatial evidence across a short registration gap.
            saved = self.pending_obstacles
            if self.active is not None:
                graph = self.graphs[self.active]
                if graph.recovery_memory > 1 and graph.blocked_anchors:
                    saved = (
                        self.active,
                        self.goal,
                        self.stamp,
                        graph.blocked_anchors.copy(),
                    )
            self.reset()
            self.observation_log = dict(status="registration_failed")
            if saved and goal == saved[1] and 0 < stamp - saved[2] <= 0.35:
                self.pending_obstacles = saved
            return None
        key, anchor = match
        graph = self.graphs[key]
        if goal not in graph.centers:
            self.reset()
            self.observation_log = dict(status="goal_mismatch")
            return None
        if (
            self.active != key
            or goal != self.goal
            or self.stamp is None
            or not 0 < stamp - self.stamp <= 0.35
        ):
            saved = self.pending_obstacles
            self.reset()
            graph.reset()
            if saved and (key, goal) == saved[:2] and 0 < stamp - saved[2] <= 0.35:
                graph.blocked_anchors = saved[3]
        self.active, self.goal, self.stamp = key, goal, stamp
        if self.temporal_registration:
            self.registration = anchor, image.copy(), origin
        crop = image.copy()
        crop[:56] = 0
        self.pose = self.player.locate(crop, anchor, graph.locator.center, stamp)
        plan = graph.plan(self.pose, goal) if self.pose is not None else None
        self.observation_log = dict(
            status=(
                "player_missing"
                if self.pose is None
                else "no_route" if plan is None else "planned"
            ),
            heading=(
                getattr(self.player, "heading_log", None)
                if self.pose is not None
                else None
            ),
        )
        if self.temporal_registration:
            self.observation_log["registration"] = "flow" if propagated else "direct"
        if plan is None:
            graph.history.clear()
            graph.remaining = 0
            return None
        plan["heading_valid"] = self.player.heading_valid
        return plan
