class NavigationState:
    def __init__(self, spatial):
        self.spatial = spatial
        self.reset()

    def reset(self):
        self.spatial.reset()
        self.goal = self.stamp = None
        self.confirmations = 0

    def step(self, mini, stamp, goal, confidence):
        if goal != self.goal:
            self.reset()
            self.goal = goal
        if self.confirmations >= 2:
            return None, True
        if self.stamp is not None:
            if stamp <= self.stamp:
                return None, False
            gap = stamp - self.stamp
            if gap > 0.35:
                self.spatial.reset()
            if gap > 0.75:
                self.confirmations = 0
        self.stamp = stamp
        if mini is None:
            self.confirmations = 0
            return None, False
        self.confirmations = self.confirmations + 1 if confidence > 0.6 else 0
        if self.confirmations >= 2:
            return None, True
        if self.confirmations:
            return None, False
        return self.spatial.observe(mini, stamp, goal), False
