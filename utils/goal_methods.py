"""Separate the requested acquisition method from a frozen teacher's goal IDs."""

from . import trial_goals

METHODS = ("walk_over", "interact")
WEAPON = {"task_id": "acquire", "params": {"item_id": "weapon"}}


def split_method(goal):
    """Validate the entire extension before projecting to the original schema."""
    if not isinstance(goal, dict) or not isinstance(goal.get("params"), dict):
        raise ValueError("Expected a goal with params")
    params = goal["params"]
    if "method" not in params:
        return goal, None
    method = params["method"]
    if (
        set(goal) != {"task_id", "params"}
        or goal["task_id"] != "acquire"
        or set(params) != {"item_id", "method"}
        or params["item_id"] != "weapon"
        or method not in METHODS
    ):
        raise ValueError("Expected acquire(weapon) with walk_over or interact")
    return {"task_id": "acquire", "params": {"item_id": "weapon"}}, method


def resolve(goal, codec, supported_method=None):
    """Keep the semantic goal for the queue and the original IDs for inference."""
    if supported_method == METHODS:
        ids = codec.encode(goal)
        return codec.decode(ids), ids
    base, requested = split_method(goal)
    if requested is not None and requested != supported_method:
        raise ValueError("The selected package does not support this acquisition method")
    ids = codec.encode(base)
    canonical = codec.decode(ids)
    if canonical == WEAPON and supported_method is not None:
        if supported_method not in METHODS:
            raise ValueError("Invalid package method")
        canonical["params"]["method"] = supported_method
    return canonical, ids


def training_key(goal):
    """Group joint supervision by both the old IDs and the requested method.

    Never infer a command from the resulting inventory or a recorded key.
    Unspecified weapon pickups need review before joint training.
    """
    base, method = split_method(goal)
    if base == WEAPON and method is None:
        raise ValueError("Weapon acquisition needs a method for joint training")
    return tuple(trial_goals.encode(base)), method
