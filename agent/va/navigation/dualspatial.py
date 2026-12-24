from .connect import clear_entry, visible_segment
import heapq
import numpy as np
from .minimap_pose import CenteredLocator, propagate

try:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
except ImportError:
    dijkstra = None


def paths(graph, start):
    offsets, neighbors, weights = graph
    if dijkstra is None or weights.dtype != np.float64:
        return _heap_paths(graph, start)
    n = len(offsets) - 1
    matrix = csr_matrix((weights, neighbors, offsets), shape=(n, n))
    cost = dijkstra(matrix, indices=start)
    # Match heap order for ties: lowest predecessor distance, then node ID.
    src = np.repeat(np.arange(n), np.diff(offsets))
    valid = np.isfinite(cost[src]) & (cost[src] + weights == cost[neighbors])
    best = np.full(n, np.inf)
    np.minimum.at(best, neighbors[valid], cost[src[valid]])
    valid &= cost[src] == best[neighbors]
    parent = np.full(n, n, dtype=np.int32)
    np.minimum.at(parent, neighbors[valid], src[valid])
    parent[parent == n] = -1
    return cost, parent


def _heap_paths(graph, start):
    offsets, neighbors, weights = graph
    cost = np.full(len(offsets) - 1, np.inf)
    parent = np.full(len(cost), -1, dtype=np.int32)
    cost[start] = 0
    queue = [(0.0, start)]
    while queue:
        distance, node = heapq.heappop(queue)
        if distance > cost[node]:
            continue
        for i in range(offsets[node], offsets[node + 1]):
            dest = int(neighbors[i])
            new = distance + weights[i]
            if new < cost[dest]:
                cost[dest] = new
                parent[dest] = node
                heapq.heappush(queue, (new, dest))
    return cost, parent


class Spatial:
    def __init__(self, atlas, centers, terrain):
        self.locator = CenteredLocator(atlas)
        self.visible_lookahead = False
        self.player = None
        self.outline = None
        self.pts = terrain["points"]
        self.walkable = terrain.get("walkable")
        self.graph = tuple(terrain[k] for k in ("offsets", "neighbors", "weights"))
        if not np.all(self.graph[2] > 0):
            raise ValueError("Invalid terrain weights")
        self.wide = None
        if "recovery_weights" in terrain:
            w = terrain["recovery_weights"]
            if w.shape != self.graph[2].shape or not np.all(np.isfinite(w) & (w > 0)):
                raise ValueError("Invalid recovery weights")
            self.wide = (*self.graph[:2], w)
            self.locator.ratio = 0.86
            self.locator.minimum = 7
        self.centers = centers
        self.cache = {}
        self.recovery_memory = 1
        self.reset()

    def reset(self):
        self.anchor = None
        if self.player is not None:
            self.player.reset()
        self.history = []
        self.blocked_anchors = []
        self.locator.cutoff = 80
        self.remaining = 0
        self.last_goal = self.previous_time = None
        self.pose = self.frame = self.anchor_time = None

    def observe(self, image, stamp, goal):
        if self.wide is None:
            pose = self.locator.locate(image)
            if pose is not None:
                self.anchor_time = stamp
            elif self.pose and 0 < stamp - self.anchor_time <= 1.5:
                pose = propagate(self.locator, self.pose, self.frame, image)
            self.pose, self.frame = pose, image.copy()
            return self.plan(pose, goal) if pose else None
        if goal != self.last_goal or (
            self.previous_time is not None
            and not 0 < stamp - self.previous_time <= 0.35
        ):
            self.reset()
        self.last_goal, self.previous_time = goal, stamp
        self.locator.cutoff = 80
        pose = self.locator.locate(image)
        if pose is None and self.wide is not None:
            self.locator.cutoff = 175 - self.locator.cutoff
            pose = self.locator.locate(image)
            if pose is None:
                self.locator.cutoff = 175 - self.locator.cutoff
        if pose is not None:
            self.anchor_time = stamp
        elif self.anchor and 0 < stamp - self.anchor_time <= 1.5:
            pose = propagate(self.locator, self.anchor, self.frame, image)
        if pose is None and self.outline is not None:
            pose = self.outline.locate(image)
            if pose is not None:
                self.anchor_time = stamp
        self.anchor = pose
        if self.player is not None:
            pose = self.player.locate(image, pose, self.locator.center, stamp)
        self.pose, self.frame = pose, image.copy()
        plan = self.plan(pose, goal) if pose else None
        if plan and self.player is not None and self.player.use_arrow:
            plan["heading_valid"] = self.player.heading_valid
        if plan is None:
            self.history.clear()
            self.remaining = 0
        return plan

    def plan(self, pose, goal):
        if goal not in self.centers:
            return None
        if goal not in self.cache:
            dest = int(np.argmin(abs(self.pts - complex(*self.centers[goal]))))
            self.cache[goal] = paths(self.graph, dest)
        cost, prev = self.cache[goal]
        gaps = abs(self.pts - complex(pose.x, pose.y))
        q = int(gaps.argmin())
        gap = float(gaps[q])
        if not np.isfinite(cost[q]):
            return None
        if gap > 12 and (
            self.walkable is None
            or not clear_entry(self.walkable, complex(pose.x, pose.y), self.pts[q])
        ):
            return None
        p = complex(pose.x, pose.y)
        if (
            self.player is not None
            and self.player.use_arrow
            and not self.player.heading_valid
        ):
            # No movement requested while bearing is missing. Do not infer a collision.
            self.history.clear()
        elif self.wide is not None:
            self.history.append(p)
            if len(self.history) == 5:
                if abs(p - self.history.pop(0)) < 4 and not self.remaining:
                    ahead = q
                    while prev[ahead] >= 0 and abs(self.pts[ahead] - p) < 16:
                        ahead = prev[ahead]
                    anchor = self.pts[ahead]
                    offsets, neighbors, w = self.wide
                    self.blocked_anchors.append(anchor)
                    self.blocked_anchors = self.blocked_anchors[-self.recovery_memory :]
                    penalty = sum(
                        100 * np.exp(-0.5 * (abs(self.pts[neighbors] - point) / 8) ** 2)
                        for point in self.blocked_anchors
                    )
                    dest = int(np.argmin(abs(self.pts - complex(*self.centers[goal]))))
                    self.detour = paths((offsets, neighbors, w + penalty), dest)
                    self.remaining = 24
            if self.remaining:
                cost, prev = self.detour
                self.remaining -= 1
        length = gap
        k = q
        while prev[k] >= 0:
            length += abs(self.pts[prev[k]] - self.pts[k])
            k = prev[k]
        while prev[q] >= 0 and abs(self.pts[q] - p) < 10:
            q = prev[q]
        if self.visible_lookahead and self.walkable is not None:
            selected = q
            for reach in (15, 20):
                while prev[q] >= 0 and abs(self.pts[q] - p) < reach:
                    q = prev[q]
                if visible_segment(self.walkable, p, self.pts[q]):
                    selected = q
            q = selected
        local = 1j * (self.pts[q] - p) * np.exp(-1j * np.deg2rad(pose.heading_deg))
        while prev[q] >= 0 and abs(self.pts[q] - p) < 55:
            q = prev[q]
        far = 1j * (self.pts[q] - p) * np.exp(-1j * np.deg2rad(pose.heading_deg))
        result = dict(
            look_deg=float(np.angle(far, deg=True)),
            turn_deg=float(np.angle(local, deg=True)),
            distance_px=float(length),
            snap_px=float(gap),
        )
        if self.wide is not None:
            result["recovery"] = prev is not self.cache[goal][1]
        return result
