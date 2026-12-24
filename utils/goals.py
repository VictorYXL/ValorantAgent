"""Shared task validation for the runtime and dataset readers."""

from copy import deepcopy
from pydantic import TypeAdapter
import json
from typing import Literal, Annotated
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parent
CAT = json.loads((ROOT / "catalog.json").read_text(encoding="utf8"))
Name = Annotated[str, Field(min_length=1, pattern=r"\S")]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Empty(Model):
    pass


class Item(Model):
    item_id: Name | None
    recipient: Literal["self", "teammate"] | None


class Ability(Model):
    ability_id: Name | None
    target_type: Literal["self", "region", "object", "none", "unknown"]
    target_id: Name | None

    @model_validator(mode="after")
    def target(self):
        if self.target_type not in ("region", "object") and self.target_id is not None:
            raise ValueError("unexpected target")
        return self


class Region(Model):
    region_id: Name | None


class BuyGoal(Model):
    task_id: Literal["buy"]
    params: Item


class UseGoal(Model):
    task_id: Literal["use_ability"]
    params: Ability


class NavigateGoal(Model):
    task_id: Literal["move_to", "hold_area", "hold_angle"]
    params: Region


class ObjectiveGoal(Model):
    task_id: Literal["pickup_spike", "plant", "defuse"]
    params: Empty


Goal = Annotated[
    BuyGoal | UseGoal | NavigateGoal | ObjectiveGoal, Field(discriminator="task_id")
]


goal_adapter = TypeAdapter(Goal)


def model_goal(row):
    return goal_adapter.validate_python(
        {k: deepcopy(row[k]) for k in ("task_id", "params")}
    ).model_dump()
