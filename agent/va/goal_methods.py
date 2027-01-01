"""Read optional, content-addressed goal declarations for frozen teachers."""

import json
import re

from utils.goal_methods import WEAPON, split_method
from .model_catalog import package_checksums


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in goal_methods.json")
    return result


def package_method(package, checksum=None):
    if not package.recurrent or WEAPON not in package.choices:
        return None
    path = package.path.parent / "goal_methods.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text("utf-8-sig"), object_pairs_hook=_unique)
    if (
        not isinstance(data, dict)
        or set(data) != {"format", "packages"}
        or data["format"] != "va.goal_methods.v1"
        or not isinstance(data["packages"], dict)
    ):
        raise ValueError("Invalid goal_methods.json")
    methods = {}
    for digest, goal in data["packages"].items():
        base, method = split_method(goal)
        if not re.fullmatch("[a-f0-9]{64}", digest) or base != WEAPON or method is None:
            raise ValueError("Invalid goal method declaration")
        methods[digest] = method
    if checksum is None:
        _, checksum = package_checksums(package.path)
    return methods.get(checksum)
