"""Browser task selection, independent of the model's supported goals."""

from utils import task_codec as codec, trial_goals
from utils.goal_methods import resolve
from utils.goals import CAT
from utils.goals import goal_adapter

TASKS = trial_goals.FIELDS["task_id"][1:]
NAMES = dict(
    buy="购买",
    move_to="移动到区域",
    hold_area="驻守区域",
    hold_angle="架点",
    use_ability="使用技能",
    pickup_spike="拾取爆能器",
    plant="安装爆能器",
    defuse="拆除爆能器",
    acquire="拾取",
    release="丢弃",
)
LABELS = dict(
    item_id="物品",
    method="拾取方式",
    recipient="接收者",
    region_id="区域",
    ability_id="技能",
    target_type="目标类型",
    target_id="目标编号",
)
TEXT = dict(
    spike="爆能器",
    weapon="任意武器",
    walk_over="自动拾取",
    interact="交互拾取",
    primary="主武器",
    secondary="副武器（手枪）",
    orb="终极技能法球",
    self="自己",
    teammate="队友",
    region="区域",
    object="对象",
    none="无目标",
    unknown="未知",
)
for agent in CAT["agents"].values():
    for ability, name in agent["abilities"].items():
        TEXT[ability] = f"{agent['name']} · {name}"
for info in CAT["maps"].values():
    for region, (zone, place) in info["regions"].items():
        area = zone[0] if zone in ("A区", "B区", "C区") else zone
        TEXT[region] = f"{info['name']} · {area}{place}"
    by_title = {}
    for region in info["regions"]:
        by_title.setdefault(TEXT[region], []).append(region)
    for title, regions in by_title.items():
        if len(regions) > 1:
            for index, region in enumerate(sorted(regions), 1):
                TEXT[region] = f"{title}（{index}）"
SCHEMA = goal_adapter.json_schema()


def properties(ref):
    return SCHEMA["$defs"][ref.split("/")[-1]]["properties"]


PARAMS = {
    task: list(properties(properties(ref)["params"]["$ref"]))
    for task, ref in SCHEMA["discriminator"]["mapping"].items()
}
PARAMS.update({k: ["item_id"] for k in trial_goals.TASKS})


def options(fields):
    return {k: [v for v in vs[1:] if v is not None] for k, vs in fields.items()}


CATALOG = dict(
    vocab=codec.VOCAB["fields"],
    tasks=TASKS,
    names=NAMES,
    labels=LABELS,
    item_aliases=trial_goals.ITEM_CODES,
    text=TEXT,
    fields=PARAMS,
    options=options(codec.VOCAB["fields"]),
)


def describe(goal, goal_codec=codec, supported_method=None):
    canonical, ids = resolve(goal, goal_codec, supported_method)
    params = canonical["params"]
    title = " · ".join(
        [NAMES.get(goal["task_id"], goal["task_id"])]
        + [TEXT.get(v, v) for v in params.values() if v is not None]
    )
    entry = dict(goal=canonical, title=title, ids=ids)
    if "method" in params:
        explicit = "method" in goal["params"]
        entry["method_source"] = "command" if explicit else "package"
        entry["title"] = " · ".join(
            (NAMES["acquire"], TEXT[params["method"]], TEXT[params["item_id"]])
        )
    return entry
