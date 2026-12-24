"""Runtime subset of the GameSkill Pico protocol module."""

from __future__ import annotations
from typing import Dict, List, Tuple

MAGIC = 0xAA


CMD_PING = 0x90
CMD_KEY_DOWN = 0x91
CMD_KEY_UP = 0x92
CMD_MOUSE_MOVE = 0x93
CMD_MOUSE_BTN = 0x94
CMD_RELEASE_ALL = 0x95


MOUSE_LEFT = 1
MOUSE_RIGHT = 2
MOUSE_MIDDLE = 3


RESP_PONG = b"PONG\n"
RESP_OK = b"OK\n"
RESP_ERR = b"ERR\n"

# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------


_KEY_TABLE: List[Tuple[str, int]] = [
    ("A", 0x04),
    ("B", 0x05),
    ("C", 0x06),
    ("D", 0x07),
    ("E", 0x08),
    ("F", 0x09),
    ("G", 0x0A),
    ("H", 0x0B),
    ("I", 0x0C),
    ("J", 0x0D),
    ("K", 0x0E),
    ("L", 0x0F),
    ("M", 0x10),
    ("N", 0x11),
    ("O", 0x12),
    ("P", 0x13),
    ("Q", 0x14),
    ("R", 0x15),
    ("S", 0x16),
    ("T", 0x17),
    ("U", 0x18),
    ("V", 0x19),
    ("W", 0x1A),
    ("X", 0x1B),
    ("Y", 0x1C),
    ("Z", 0x1D),
    ("1", 0x1E),
    ("2", 0x1F),
    ("3", 0x20),
    ("4", 0x21),
    ("5", 0x22),
    ("6", 0x23),
    ("7", 0x24),
    ("8", 0x25),
    ("9", 0x26),
    ("0", 0x27),
    ("ENTER", 0x28),
    ("ESCAPE", 0x29),
    ("BACKSPACE", 0x2A),
    ("TAB", 0x2B),
    ("SPACE", 0x2C),
    ("LCTRL", 0xE0),
    ("LSHIFT", 0xE1),
    ("LALT", 0xE2),
    ("LGUI", 0xE3),
    ("RCTRL", 0xE4),
    ("RSHIFT", 0xE5),
    ("RALT", 0xE6),
    ("RGUI", 0xE7),
    ("F1", 0x3A),
    ("F2", 0x3B),
    ("F3", 0x3C),
    ("F4", 0x3D),
    ("F5", 0x3E),
    ("F6", 0x3F),
    ("F7", 0x40),
    ("F8", 0x41),
    ("F9", 0x42),
    ("F10", 0x43),
    ("F11", 0x44),
    ("F12", 0x45),
]

# aliases
_ALIASES = {
    "CTRL": "LCTRL",
    "CONTROL": "LCTRL",
    "SHIFT": "LSHIFT",
    "ALT": "LALT",
    "ESC": "ESCAPE",
    "RETURN": "ENTER",
    "SPC": "SPACE",
}

NAME_TO_ID: Dict[str, int] = {}
ID_TO_NAME: Dict[int, str] = {}
NAME_TO_USAGE: Dict[str, int] = {}
ID_TO_USAGE: Dict[int, int] = {}

for _name, _usage in _KEY_TABLE:
    NAME_TO_ID[_name] = _usage
    ID_TO_NAME[_usage] = _name
    NAME_TO_USAGE[_name] = _usage
    ID_TO_USAGE[_usage] = _usage


def normalize_key(name: str) -> str:
    n = name.strip().upper()
    return _ALIASES.get(n, n)


def key_id(name: str) -> int:
    n = normalize_key(name)
    if n not in NAME_TO_ID:
        raise KeyError(f"Unknown key {name} ({n})")
    return NAME_TO_ID[n]


def mouse_button_id(button: str) -> int:
    b = button.strip().lower()
    if b in ("l", "left", "lbutton"):
        return MOUSE_LEFT
    if b in ("r", "right", "rbutton"):
        return MOUSE_RIGHT
    if b in ("m", "middle", "mbutton"):
        return MOUSE_MIDDLE
    raise KeyError(f"Unknown button: {button}")


def _checksum(data: bytes) -> int:
    x = 0
    for b in data:
        x ^= b
    return x & 0xFF


def encode_frame(cmd: int, payload: bytes = b"") -> bytes:
    if len(payload) > 8:
        raise ValueError("Payload exceeds eight bytes")
    body = bytes([cmd & 0xFF, len(payload) & 0xFF]) + payload
    return bytes([MAGIC]) + body + bytes([_checksum(body)])


def encode_ping() -> bytes:
    return encode_frame(CMD_PING)


def encode_key_down(name: str) -> bytes:
    return encode_frame(CMD_KEY_DOWN, bytes([key_id(name) & 0xFF]))


def encode_key_up(name: str) -> bytes:
    return encode_frame(CMD_KEY_UP, bytes([key_id(name) & 0xFF]))


def encode_mouse_move(dx: int, dy: int) -> bytes:

    dx = max(-32767, min(32767, int(dx)))
    dy = max(-32767, min(32767, int(dy)))
    payload = dx.to_bytes(2, "little", signed=True) + dy.to_bytes(
        2, "little", signed=True
    )
    return encode_frame(CMD_MOUSE_MOVE, payload)


def encode_mouse_btn(button: str, down: bool) -> bytes:
    return encode_frame(
        CMD_MOUSE_BTN, bytes([mouse_button_id(button), 1 if down else 0])
    )


def encode_release_all() -> bytes:
    return encode_frame(CMD_RELEASE_ALL)
