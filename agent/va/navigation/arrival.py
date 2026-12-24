import numpy as np


class ArrivalReview:
    def __init__(self, xy, labels, classes):
        self.xy = np.asarray(xy, dtype=np.float64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.classes = classes
        self.previous = None

    def reset(self):
        self.previous = None

    def step(self, pose, visual, goal, proposed):
        if pose is None:
            self.reset()
            return False
        sq = ((self.xy - pose) ** 2).sum(1)
        d = np.full(self.classes, np.inf)
        np.minimum.at(d, self.labels, sq)
        p = np.exp(-0.5 * d / 15**2)
        p /= max(p.sum(), 1e-12)
        f = (p + 0.005) * (visual + 0.005) ** 0.25
        ok = p.max() > 0 and (
            p.argmax() == goal or (visual.argmax() == goal and f.argmax() == goal)
        )
        done = bool(proposed and ok and self.previous == goal)
        self.previous = goal if ok else None
        return done


class ArrivalEvidence(ArrivalReview):
    def evidence(self, pose, visual, goal, spatial):
        if pose is None or spatial.sum() <= 0:
            self.reset()
            return False
        d = np.full(self.classes, np.inf)
        np.minimum.at(d, self.labels, ((self.xy - pose) ** 2).sum(1))
        p = np.exp(-0.5 * d / 15**2)
        p /= max(p.sum(), 1e-12)
        features = []
        for q in (visual, spatial, p):
            a = q[goal]
            b = np.delete(q, goal).max()
            features.extend((a, (a - b) / (a + b + 1e-6)))
        prev = self.previous
        self.previous = goal, features
        return features + (
            prev[1] if prev is not None and prev[0] == goal else [0.0] * 6
        )


class LearnedArrival(ArrivalEvidence):
    def __init__(self, xy, labels, classes, path):
        super().__init__(xy, labels, classes)
        with np.load(path, allow_pickle=False) as weights:
            self.w, self.b, self.out, self.bias = (
                weights[k] for k in ("0.weight", "0.bias", "2.weight", "2.bias")
            )

    def step(self, pose, visual, goal, spatial):
        prev = self.previous
        pair = self.evidence(pose, visual, goal, spatial)
        if not pair or prev is None or prev[0] != goal:
            return False
        x = np.asarray(pair, dtype=np.float32) * 5
        h = self.w @ x + self.b
        h = h / (1 + np.exp(-np.clip(h, -80, 80)))
        return bool((self.out @ h + self.bias).item() >= 0)
