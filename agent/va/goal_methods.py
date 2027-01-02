"""Read acquisition methods from the selected teacher's goals.json."""

from utils.goal_methods import METHODS, WEAPON


def package_method(package):
    if not package.recurrent:
        return None
    from utils import joint_goals

    if package.goal_codec is joint_goals:
        return METHODS
    methods = []
    for name, goal in zip(package.goals, package.choices):
        if goal != WEAPON:
            if name.startswith("acquire weapon "):
                raise ValueError("Weapon declaration has a non-weapon goal vector")
            continue
        if name == "acquire weapon":
            methods.append(None)
        elif name.startswith("acquire weapon ") and name.removeprefix("acquire weapon ") in METHODS:
            methods.append(name.removeprefix("acquire weapon "))
        else:
            raise ValueError(f"Invalid weapon goal declaration: {name}")
    if len(methods) > 1:
        raise ValueError("A frozen teacher supports only one weapon pickup method")
    return methods[0] if methods else None
