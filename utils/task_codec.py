"""Frozen v0.2 goal codec. Serialize its version alongside model weights."""

import json
from pathlib import Path

from .goals import model_goal

VOCAB = json.loads(
    Path(__file__).with_name("task_vocab_v1.json").read_text(encoding="utf8")
)
FIELDS = tuple(VOCAB["fields"])
VERSION = VOCAB["version"]
INDEX = {k: {v: i for i, v in enumerate(vals)} for k, vals in VOCAB["fields"].items()}


def encode(goal):
    """Encode a goal, never location or quality. Zero is absent, 1 is null."""
    if set(goal) != {"task_id", "params"}:
        raise ValueError("Pass only row['goal']")
    g = model_goal(goal)
    values = {"task_id": g["task_id"], **g["params"]}
    ids = []
    for k in FIELDS:
        if k not in values:
            ids.append(0)
            continue
        v = values[k]
        if k == "item_id" and isinstance(v, str):
            v = VOCAB["item_aliases"].get(v.casefold(), v)
        if v not in INDEX[k] or INDEX[k][v] == 0:
            raise ValueError(f"Unregistered {k}: {v!r}")
        ids.append(INDEX[k][v])
    return ids


def decode(ids):
    if len(ids) != len(FIELDS):
        raise ValueError("Wrong slot count")
    row = {}
    for k, i in zip(FIELDS, ids):
        if type(i) != int or not 0 <= i < len(VOCAB["fields"][k]):
            raise ValueError(k)
        if i:
            row[k] = VOCAB["fields"][k][i]
    goal = {"task_id": row.pop("task_id", None), "params": row}
    if encode(goal) != list(ids):
        raise ValueError("Invalid slot combination")
    return goal
