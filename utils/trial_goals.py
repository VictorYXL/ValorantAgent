"""Append-only vocabulary for experimental packages. The frozen codec stays intact."""

from . import task_codec as base

VERSION = "goal_v1_trial"
TASKS = ("acquire", "release")
SLOTS = ("primary", "secondary")
ITEMS = ("spike", "orb", "weapon", *SLOTS)
# Shared wire names for saved queues and exported package labels.
ITEM_CODES = {item: code for code, item in base.VOCAB["item_aliases"].items()}
FIELDS = {
    **base.VOCAB["fields"],
    "task_id": [*base.VOCAB["fields"]["task_id"], *TASKS],
    "item_id": [*base.VOCAB["fields"]["item_id"], *ITEMS],
}
# The frozen purchase vocabulary interleaves weapons and armor.
WEAPON_IDS = frozenset((*range(2, 7), *range(10, 23)))
ITEM_IDS = WEAPON_IDS | {FIELDS["item_id"].index(k) for k in ITEMS}


def field_sizes(*, include_slots=True):
    """The original trial vocabulary ended immediately before the slot names."""
    return [
        len(values) if include_slots or field != "item_id" else len(values) - len(SLOTS)
        for field, values in FIELDS.items()
    ]


def encode(goal):
    if not isinstance(goal, dict) or set(goal) != {"task_id", "params"}:
        raise ValueError("Expected a single goal with params")
    task = goal["task_id"]
    if task not in TASKS:
        return base.encode(goal)
    params = goal["params"]
    if not isinstance(params, dict) or set(params) != {"item_id"}:
        raise ValueError("Expected one item_id")
    item = params["item_id"]
    if not isinstance(item, str):
        raise ValueError("Expected an item name")
    item = base.VOCAB["item_aliases"].get(item.casefold(), item)
    item_id = FIELDS["item_id"].index(item)
    if item_id not in ITEM_IDS:
        raise ValueError("Unknown trial item")
    return [FIELDS["task_id"].index(task), item_id, 0, 0, 0, 0, 0]


def decode(ids):
    if len(ids) != len(FIELDS) or any(type(i) is not int for i in ids):
        raise ValueError("Expected seven integer goal IDs")
    task, item, *rest = ids
    if task < len(base.VOCAB["fields"]["task_id"]):
        return base.decode(ids)
    if task >= len(FIELDS["task_id"]) or item not in ITEM_IDS or any(rest):
        raise ValueError("Invalid trial goal")
    return {
        "task_id": FIELDS["task_id"][task],
        "params": {"item_id": FIELDS["item_id"][item]},
    }


def selectable(goal):
    """Legacy package IDs remain decodable for archived recordings."""
    return goal["task_id"] != "release" or goal["params"]["item_id"] in (*SLOTS, "spike")
