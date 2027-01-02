"""Model packages contain data only. Protocols are implemented by the launcher."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from utils import joint_goals, task_codec as codec, trial_goals
from .recurrent_config import RecurrentConfig


@dataclass(frozen=True)
class Package:
    path: Path
    goals: dict
    protocol: str
    expected: str | None = None
    sequences: tuple = ()
    recurrent: RecurrentConfig | None = None

    @property
    def goal_codec(self):
        if self.recurrent and self.recurrent.goal_version == joint_goals.VERSION:
            return joint_goals
        return trial_goals if self.recurrent else codec

    def encode_group(self, rows):
        if len(rows) == 1 and rows[0] in self.goals.values():
            return rows[0]
        for names, encoded in self.sequences:
            if [self.goals[name] for name in names] == rows:
                return list(encoded)
        raise ValueError("Unsupported goal combination")

    @property
    def rolling(self):
        return self.protocol in ("waypoints", "controls_v1", "unified_v1", "recurrent_v1")

    @property
    def limit(self):
        return (
            3
            if self.protocol == "visit"
            else max((len(k) for k, _ in self.sequences), default=1)
        )

    @property
    def choices(self):
        return [self.goal_codec.decode(row) for row in self.goals.values()]


def package_checksums(path):
    """Identify the policy and its companion assets independently of install path."""
    files = {}
    for asset in path.iterdir():
        if asset.suffix.lower() in {".pt", ".json", ".npz", ".png"} and asset.is_file():
            with asset.open("rb") as stream:
                files[asset.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return files["policy.pt"], hashlib.sha256(manifest).hexdigest()


def read_package(path):
    if (path / "demo.json").exists():
        raise ValueError("Legacy demonstration package")
    if not (path / "policy.pt").is_file():
        raise ValueError("Missing policy.pt")
    goals = json.loads((path / "goals.json").read_text("utf-8-sig"))
    if not isinstance(goals, dict) or not goals:
        raise ValueError("Expected nonempty goals.json")
    # Only pre-manifest open-loop packages require compatibility defaults.
    meta = path / "model.json"
    if meta.is_file():
        config = json.loads(meta.read_text("utf-8-sig"))
    else:
        config = {
            "protocol": {"va_v0.1": "sequence", "va_e1": "visit"}.get(
                path.name, "waypoints"
            )
        }
    # Older launchers must reject packages requiring the recurrent decoder.
    # The external action format remains unified_v1.
    if isinstance(config, dict) and config.get("protocol") in (
        "unified_motion_v1", "unified_visual_v1"
    ):
        nav = json.loads((path / "navigation.json").read_text("utf-8"))
        if (
            not isinstance(nav, dict)
            or nav.get("motion_decoder") != "gru_v1"
            or nav.get("motion_history") != 4
            or not (path / "motion.pt").is_file()
        ):
            raise ValueError("Incomplete recurrent motion package")
        if (config["protocol"] == "unified_visual_v1") != (nav.get("visual_arrival") is True):
            raise ValueError("Inconsistent visual arrival package")
        config["protocol"] = "unified_v1"
    if not isinstance(config, dict) or config.get("protocol") not in (
        "waypoints",
        "controls_v1",
        "recurrent_v1",
        "unified_v1",
        "sequence",
        "visit",
    ):
        raise ValueError("Unsupported action protocol")
    sequences = {}
    entries = config.get("sequences", [])
    if not isinstance(entries, list):
        raise ValueError("Expected a list of goal sequences")
    for entry in entries:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("names"), list)
            or not isinstance(entry.get("ids"), list)
        ):
            raise ValueError("Invalid goal sequence")

        names = tuple(entry["names"])
        ids = tuple(entry["ids"])
        if (
            config["protocol"] not in ("waypoints", "unified_v1")
            or not 2 <= len(names) <= 3
            or any(not isinstance(k, str) for k in names)
            or names in sequences
            or ids in sequences.values()
            or list(ids) in goals.values()
            or any(k not in goals for k in names)
            or len(ids) != 7
            or any(
                type(i) is not int or not 0 <= i < bound
                for i, bound in zip(ids, (9, 153, 4, 326, 132, 6, 326))
            )
        ):
            raise ValueError("Invalid goal sequence encoding")
        sequences[names] = ids
    recurrent = None
    if config["protocol"] == "recurrent_v1":
        recurrent = RecurrentConfig.parse(config)
    package = Package(
        path, goals, config["protocol"], config.get("sha256"), tuple(sequences.items()), recurrent
    )
    if any(not isinstance(row, list) for row in goals.values()):
        raise ValueError("Expected goal vectors")
    for choice in package.choices:
        if not package.rolling and choice["task_id"] != "buy":
            raise ValueError("Open-loop packages support purchases only")
    return package


def _catalog_order(item):
    """Keep stable releases ahead of diagnostic packages in the console."""
    name, package = item
    parsed = re.fullmatch(r"v([0-9]+)\.([0-9]+)(?:_e([0-9]+))?", name)
    version = ()
    stable = False
    if parsed:
        stable = parsed[3] is None
        version = tuple(map(int, parsed.groups("0")))
    return (
        stable,
        package.recurrent is None,
        package.rolling,
        version,
        name.casefold(),
    )


def discover(root):
    packages = {}
    for path in root.iterdir():
        if not path.is_dir() or not (path / "goals.json").is_file():
            continue
        try:
            packages[path.name] = read_package(path)
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            print(f"Skipping {path.name}: {exc}")
    return dict(sorted(packages.items(), key=_catalog_order, reverse=True))
