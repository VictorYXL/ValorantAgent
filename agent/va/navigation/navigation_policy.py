import cv2
import numpy as np
import torch
from .dualspatial import Spatial
from .navstate import NavigationState


class NavigationPolicy:
    def __init__(self, atlas, centers, vocab, reader, actor, terrain):
        self.state = NavigationState(Spatial(atlas, centers, terrain))
        self.indices = {name: vocab.index(name) for name in centers}
        self.reader = reader.eval()
        self.actor = actor.eval()

    def reset(self):
        self.state.reset()

    @torch.inference_mode()
    def predict(self, mini, stamp, goal):
        result = dict(plan=None, score=0.0, done=False, keys=[], yaw=0.0)
        if (
            goal not in self.indices
            or not np.isfinite(stamp)
            or not isinstance(mini, np.ndarray)
            or mini.shape != (384, 384, 3)
            or mini.dtype != np.uint8
        ):
            self.reset()
            return result
        crop = cv2.resize(mini[:56], (248, 36), interpolation=cv2.INTER_AREA)
        gray = torch.from_numpy(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
        score = float(self.reader(gray[None])[0, self.indices[goal]])
        if not np.isfinite(score):
            self.reset()
            return result
        plan, done = self.state.step(mini, stamp, goal, score)
        result.update(plan=plan, score=score, done=done)
        if plan is None or done:
            return result
        u, v = np.deg2rad([plan["turn_deg"], plan["look_deg"]])
        features = torch.tensor(
            [[np.cos(u), np.sin(u), np.cos(v), np.sin(v)]], dtype=torch.float32
        )
        p = self.actor(features)[0]
        if torch.isfinite(p).all():
            result["keys"] = list(
                ("W", "WD", "D", "SD", "S", "SA", "A", "WA")[int(p[:8].argmax())]
            )
            result["yaw"] = float(np.rad2deg(0.18) * p[8].clamp(-1, 1))
        return result
