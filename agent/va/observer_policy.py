"""Convert a single goal or an ordered visit into one safe action sequence."""

import numpy as np
import torch
from PIL import Image

STEP = 0.1
SLOTS = (("短炮", "正义", "追猎"), ("狂徒", "幻影", "莽侠"), ("重型护甲", "轻型护甲"))


def validate_visit(ids, goals, limit):
    rows = ids if ids and isinstance(ids[0], list) else [ids]
    if not 1 <= len(rows) <= limit:
        raise ValueError("Unsupported item count")
    used = set()
    for row in rows:
        name = next((k for k, v in goals.items() if v == row), None)
        slot = next((i for i, names in enumerate(SLOTS) if name in names), None)
        if slot is None or slot in used:
            raise ValueError("Expected a self purchase with one item per slot")
        used.add(slot)
    return rows


def schedule(raw, size, count):
    if raw.shape != (count * 12, 4) or not np.isfinite(raw).all():
        raise ValueError("Invalid prediction")
    keys = np.flatnonzero(raw[:, 0] > 0.5).tolist()
    clicks = np.flatnonzero(raw[:, 1] > 0.5).tolist()
    if keys != [0, len(raw) - 1] or clicks != list(range(8, len(raw), 12)):
        raise ValueError("Invalid purchase action sequence")
    x, y = 480.0, 270.0
    width, height = size
    actions = [dict(op="B", time=0.0)]
    for i, (_, _, dx, dy) in enumerate(raw):
        x += float(dx)
        y += float(dy)
        if 1 <= i % 12 <= 8:
            xy = [round(x * width / 960), round(y * height / 540)]
            if not (0 <= xy[0] < width and 0 <= xy[1] < height):
                raise ValueError("Prediction outside bounds")
            actions.append(dict(op="move", time=i * STEP, xy=xy))
        if i in clicks:
            actions.append(dict(op="click", time=i * STEP))
    actions.append(dict(op="B", time=keys[-1] * STEP))
    return actions


def load_policy(model):
    from agent.va.model_catalog import read_package

    package = read_package(model)
    if package.recurrent:
        from agent.va.recurrent_policy import load

        return load(package)
    if package.protocol == "unified_v1":
        from agent.va.unified_policy import Predictor

        return Predictor(package)
    goals = package.goals
    limit = package.limit
    rolling = package.rolling
    if package.protocol == "controls_v1" and (model / "navigation.json").is_file():
        from agent.va.navigation import Predictor

        return Predictor(package)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = torch.jit.load(str(model / "policy.pt"), map_location=device).eval()

    if package.protocol == "controls_v1":
        from agent.execution.control_protocol import Predictor

        predict = Predictor(package, policy)
        predict(np.zeros((144, 256, 3), dtype=np.uint8), next(iter(goals.values())))
        predict.reset()
        return predict

    def predict(image, goal):
        if rolling:
            group = goal if goal and isinstance(goal[0], list) else [goal]
            rows = [package.encode_group(group)]
        else:
            rows = validate_visit(goal, goals, limit)
        rgb = (
            image
            if rolling
            else np.array(image.resize((256, 144), Image.Resampling.BILINEAR))
        )
        with torch.inference_mode(), torch.jit.optimized_execution(False):
            frame = torch.from_numpy(rgb).permute(2, 0, 1)[None, None].to(device)
            out = policy(frame, torch.tensor(rows, device=device)).float().cpu().numpy()
        if out.shape != (len(rows), 12, 4):
            raise ValueError("Action and goal counts differ")
        if rolling:
            from utils.va_protocol import decode_waypoints

            return decode_waypoints(out[0])
        raw = out.reshape(-1, 4)
        return schedule(raw, image.size, len(rows)), raw.round(4).tolist()

    sample = next(iter(goals.values()))
    predict(
        (
            np.zeros((144, 256, 3), dtype=np.uint8)
            if rolling
            else Image.new("RGB", (256, 144))
        ),
        sample,
    )
    return predict
