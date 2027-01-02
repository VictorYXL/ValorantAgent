"""Append an explicit method to the frozen seven-field trial encoding."""

from . import trial_goals
from .goal_methods import METHODS, WEAPON, split_method

VERSION = "goal_v2_method"
FIELDS = {**trial_goals.FIELDS, "method": [None, *METHODS]}


def encode(goal):
    base, method = split_method(goal)
    if base == WEAPON and method is None:
        raise ValueError("A joint policy requires an explicit weapon acquisition method")
    return [*trial_goals.encode(base), FIELDS["method"].index(method)]


def decode(ids):
    if len(ids) != 8 or type(ids[-1]) is not int or not 0 <= ids[-1] <= len(METHODS):
        raise ValueError("Expected eight goal fields including a valid method")
    goal = trial_goals.decode(ids[:-1])
    if (goal == WEAPON) != bool(ids[-1]):
        raise ValueError("Only weapon acquisition requires a method")
    if ids[-1]:
        goal["params"]["method"] = METHODS[ids[-1] - 1]
    return goal
