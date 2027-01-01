import sys

import os
import re
import json
import threading
import time
import webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = Path(__file__).resolve().parent


def configured_port():
    value = os.getenv("VA_PICO_PORT")
    if not value and os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                value = winreg.QueryValueEx(key, "VA_PICO_PORT")[0]
        except FileNotFoundError:
            pass
    port = (value or "COM4").strip().upper()
    if not re.fullmatch(r"COM[1-9][0-9]*", port):
        raise ValueError("Invalid VA_PICO_PORT")
    return port


PICO_PORT = configured_port()
ROOT = HERE.parents[2]

sys.path.insert(0, str(HERE.parents[1]))
MODEL_DIR = Path(os.getenv("VA_MODEL_DIR", ROOT / "models" / "va"))
from utils import task_codec as codec
from agent.capture.recording import recorder

from agent.va.model_catalog import discover, package_checksums, read_package

TASK_LIST_DIR = Path(os.getenv("VA_TASK_LIST_DIR", ROOT / "data" / "va_task_lists"))
if not MODEL_DIR.is_dir():
    raise SystemExit(
        f"Set VA_MODEL_DIR to a directory of model packages. Missing {MODEL_DIR}"
    )
PACKAGES = discover(MODEL_DIR)
AVAILABLE = list(PACKAGES)
if not AVAILABLE:
    raise RuntimeError(f"No compatible packages in {MODEL_DIR}")
VERSION = AVAILABLE[0]
PACKAGE = PACKAGES[VERSION]
MODEL = PACKAGE.path
GOALS = PACKAGE.goals
SHA = PACKAGE_SHA = None
HOST = "127.0.0.1:8765"
if os.name == "nt":
    from agent.capture.window import u, game
else:
    u = None

from utils.trial_goals import selectable
from utils.goal_methods import METHODS
from agent.va.goal_methods import package_method
from scripts.agent.selection import CATALOG, PARAMS, describe, options
from agent.va.observer_policy import SLOTS, validate_visit


def configure(package):
    method = package_method(package)
    choices = [
        describe(g, package.goal_codec, method)["goal"]
        for g in package.choices
        if selectable(g)
    ]
    fields = package.goal_codec.FIELDS if package.recurrent else codec.VOCAB["fields"]
    params = PARAMS.copy()
    menu = options(fields)
    if method is not None:
        params["acquire"] = [*params["acquire"], "method"]
        menu["method"] = list(METHODS)
    CATALOG.update(
        model=package.path.name,
        weapon_method=method,
        fields=params,
        vocab=fields,
        options=menu,
        basket_limit=package.limit,
        slots=SLOTS,
        # Legacy visits use slot constraints. Rolling packages declare exact sequences.
        purchase_sequences=(
            None
            if package.protocol == "visit"
            else [
                [
                    codec.decode(package.goals[name])["params"]["item_id"]
                    for name in names
                ]
                for names, _ in package.sequences
            ]
        ),
        choices=choices,
        tasks=list(dict.fromkeys(g["task_id"] for g in choices)),
        buy_items=[g["params"]["item_id"] for g in choices if g["task_id"] == "buy"],
    )


configure(PACKAGE)
lock = threading.RLock()
cancel = threading.Event()
skipping = threading.Event()
cancel.skipping = skipping
closing = threading.Event()
worker = None
infer = None
state = dict(
    ending=False,
    end_error=False,
    record_enabled=True,
    loop_timeout_s=48,
    queue=[],
    cursor=0,
    revision=0,
    models=AVAILABLE,
    model=VERSION,
    loop=PACKAGE.rolling,
    ready=False,
    loading=False,
    running=False,
    status="请加载模型",
    output=None,
    focused=False,
)


def select_model(name, packages=None):
    global VERSION, MODEL, SHA, PACKAGE_SHA, GOALS, PACKAGE
    package = (packages if packages is not None else PACKAGES)[name]
    configure(package)
    if packages is not None:
        PACKAGES.clear()
        PACKAGES.update(packages)
        AVAILABLE[:] = packages
    VERSION, MODEL, SHA, PACKAGE_SHA, GOALS, PACKAGE = (
        name,
        package.path,
        None,
        None,
        package.goals,
        package,
    )
    state.update(
        model=name,
        loop_timeout_s=48,
        loop=PACKAGE.rolling,
        revision=state["revision"] + 1,
        status="请加载模型",
        output=None,
    )


def queue_entry(goal):
    # Never trust serialized action data, titles or IDs. Encode the goals again.
    group = goal if isinstance(goal, list) else [goal]
    if not 1 <= len(group) <= CATALOG["basket_limit"]:
        raise ValueError("Unsupported task combination")
    schema = PACKAGE.goal_codec
    parts = [describe(g, schema, CATALOG["weapon_method"]) for g in group]
    if not all(selectable(p["goal"]) for p in parts):
        raise ValueError("Release requires primary, secondary or spike")
    ids = [p["ids"] for p in parts]
    if any(row not in GOALS.values() for row in ids):
        raise ValueError("Unsupported goal")
    if len(parts) == 1:
        return parts[0]
    if PACKAGE.rolling:
        PACKAGE.encode_group(ids)
    else:
        validate_visit(ids, GOALS, CATALOG["basket_limit"])
    return dict(
        goal=[p["goal"] for p in parts],
        ids=ids,
        title="一次开店 · " + " → ".join(p["goal"]["params"]["item_id"] for p in parts),
    )


_list_support = {}


def task_lists(all_names=None, preferred=None):
    available = {}
    try:
        paths = list(TASK_LIST_DIR.iterdir())
    except OSError:
        return available
    for path in paths:
        if path.suffix.lower() != ".json" or path.is_symlink():
            continue
        try:
            if all_names is not None and path.is_file():
                all_names.append(path.name)
            info = path.stat()
            if not path.is_file() or info.st_size > 4194304:
                continue
            key = (id(PACKAGE), CATALOG["weapon_method"], info.st_mtime_ns, info.st_size)
            if _list_support.get(path, (None,))[0] != key:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                tasks = data.get("tasks") if isinstance(data, dict) else None
                valid = (
                    isinstance(tasks, list)
                    and bool(tasks)
                    and data.get("format") == "test_va.queue.v1"
                )
                explicit = False
                if valid:
                    try:
                        for goal in tasks:
                            entry = queue_entry(goal)
                            explicit |= entry.get("method_source") == "command"
                    except (
                        ValueError,
                        TypeError,
                        KeyError,
                        IndexError,
                        AttributeError,
                    ):
                        valid = False
                _list_support[path] = key, valid, explicit
            if _list_support[path][1]:
                available[path.name] = path
                if preferred is not None and _list_support[path][2]:
                    preferred.append(path.name)
        except (OSError, ValueError):
            continue
    return available


def edit_queue(change):
    items = state["queue"]
    pos = state["cursor"]
    action = change["action"]
    if action == "add":
        count = change.get("count", 1)
        if type(count) != int or not 1 <= count <= 100:
            raise ValueError
        extra = change.get("extra", [])
        if not isinstance(extra, list):
            raise ValueError
        entry = queue_entry([change["goal"], *extra])
        items.extend([entry] * count)
    elif action in ("restore", "load_list"):
        if action == "load_list":
            path = task_lists()[change["name"]]
            with path.open("rb") as stream:
                raw = stream.read(4194305)
            if len(raw) > 4194304:
                raise ValueError
            payload = json.loads(raw.decode("utf-8-sig"))
        else:
            payload = change["list"]
        if not isinstance(payload, dict) or payload.get("format") != "test_va.queue.v1":
            raise ValueError
        saved = payload.get("tasks")
        if not isinstance(saved, list) or not saved:
            raise ValueError
        entries = [queue_entry(goal) for goal in saved]
        items[:] = entries
        pos = 0
        state.update(output=None, status=f"已加载 {len(items)} 项任务")
    elif action == "reset":
        pos = 0
    elif action == "clear":
        items.clear()
        pos = 0
    else:
        i = change["index"]
        if type(i) != int or not 0 <= i < len(items):
            raise ValueError
        if action == "select":
            pos = i
        elif action == "delete":
            items.pop(i)
            if i < pos:
                pos -= 1
        elif action in ("up", "down"):
            j = i + (-1 if action == "up" else 1)
            if not 0 <= j < len(items):
                raise ValueError
            items[i], items[j] = items[j], items[i]
            if min(i, j) < pos <= max(i, j):
                pos = min(i, j)
        else:
            raise ValueError
    state.update(cursor=pos, revision=state["revision"] + 1)
    if state["ready"]:
        state["status"] = "等待 F8" if pos < len(items) else "没有待执行任务"


def load():
    global infer, SHA, PACKAGE_SHA
    try:
        if read_package(MODEL) != PACKAGE:
            raise ValueError("Package changed, refresh the list")
        SHA, PACKAGE_SHA = package_checksums(MODEL)
        if PACKAGE.expected is not None and SHA != PACKAGE.expected:
            raise ValueError("Model checksum mismatch")
        if package_method(PACKAGE, PACKAGE_SHA) != CATALOG["weapon_method"]:
            raise ValueError("Goal declarations changed, refresh the list")
        from agent.runtime import prepare

        infer = prepare(MODEL, u)
        state.update(status="模型已就绪", ready=True)
    except Exception as exc:
        state.update(status="加载失败 · " + str(exc))
    finally:
        state["loading"] = False


def finish_experiment():
    global infer, worker
    errors = []
    if worker:
        worker.join()
        worker = None
    try:
        recorder.stop()
    except Exception as exc:
        errors.append("保存录像失败：" + str(exc))
    try:
        import gc

        if hasattr(infer, "close"):
            infer.close()
        infer = None
        gc.collect()
        torch = sys.modules.get("torch")
        if torch and torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception as exc:
        errors.append("清理显存失败：" + str(exc))
    with lock:
        if not errors:
            state.update(queue=[], cursor=0, revision=state["revision"] + 1)
        state.update(
            ending=False,
            end_error=bool(errors),
            ready=False,
            running=False,
            status=" · ".join(errors) if errors else "实验已结束 · 模型已卸载",
        )


def end_experiment():
    with lock:
        if (
            state["ending"]
            or state["loading"]
            or not (state["ready"] or state["end_error"])
        ):
            return
        state.update(ending=True, ready=False, status="正在结束实验并保存结果")
        cancel.set()
        threading.Thread(target=finish_experiment).start()


def advance_queue(message):
    """Called under lock only after execution or an explicit skip."""
    state["cursor"] += 1
    state["revision"] += 1
    if state["cursor"] == len(state["queue"]):
        end_experiment()
    else:
        state["status"] = message + " · 等待 F8"


def perform(job, hwnd, title):
    try:
        result = infer(job, hwnd, cancel)
        result["title"] = title
    except Exception as exc:
        status = "执行中止 · " + str(exc)
        result = None
    with lock:
        state.update(running=False, output=result)
        if state["ending"]:
            return
        if skipping.is_set():
            advance_queue("Skipped")
        elif cancel.is_set():
            state["status"] = "执行已中止 · 保留当前任务"
        elif result is None:
            state["status"] = status
        elif result.get("error"):
            state["status"] = result["error"] + " · 保留当前任务"
        elif result.get("termination") == "model_failed":
            state["status"] = "Model reported failure. Task retained."
        else:
            message = (
                "Model stopped. Check the recording." if result.get("loop") else "动作已发送"
            )
            advance_queue(message)


def handle(key, hwnd):
    global worker
    if key == "F12":
        end_experiment()
        return
    with lock:
        if state["ending"] or not state["ready"]:
            return
        if key == "F9":
            if not hwnd or state["cursor"] >= len(state["queue"]):
                return
            if state["running"]:
                skipping.set()
                cancel.set()
                state["status"] = "正在停止并跳过当前任务"
            else:
                advance_queue("Skipped")
            return
        if key != "F8" or not hwnd or state["running"]:
            return
        pos = state["cursor"]
        if pos >= len(state["queue"]):
            state.update(status="没有待执行任务")
            return
        selection = state["queue"][pos]
        goal = selection["goal"]
        ids = selection["ids"]
        try:
            checked = queue_entry(goal)
            if checked["ids"] != ids or checked["goal"] != goal:
                raise ValueError("Stale queue entry")
        except (KeyError, ValueError, TypeError, AttributeError, IndexError):
            state.update(status="当前模型不支持该任务或拾取方式 · 请重新选择")
            return
        job = dict(
            queue_index=pos + 1,
            queue_length=len(state["queue"]),
            device=f"Pico {PICO_PORT}",
            pico_port=PICO_PORT,
            policy_sha256=SHA,
            package_sha256=PACKAGE_SHA,
            goal=goal,
            goal_ids=ids,
            loop_timeout_s=state["loop_timeout_s"],
            record=state["record_enabled"],
            execute=True,
        )
        if "method_source" in selection:
            job["method_source"] = selection["method_source"]
        skipping.clear()
        cancel.clear()
        state.update(
            status="正在采集画面并执行",
            running=True,
            output=None,
        )
        worker = threading.Thread(target=perform, args=(job, hwnd, selection["title"]))
        worker.start()


def monitor():
    shortcuts = {123: "F12", 120: "F9", 119: "F8"}
    previous = set(shortcuts)
    target = None
    foreground = None
    hwnd = None
    while not closing.is_set():
        try:
            current = u.GetForegroundWindow()
            if current != foreground:
                hwnd = game()
                foreground = current
                state["focused"] = bool(hwnd)
            if state["running"] and current != target:
                cancel.set()
            down = {vk for vk in shortcuts if u.GetAsyncKeyState(vk) & 0x8000}
            pressed = down - previous
            previous = down
            for vk, key in shortcuts.items():
                if vk in down:
                    if vk in pressed:
                        if key == "F8" and not state["running"]:
                            target = hwnd
                        handle(key, hwnd)
                    break
        except Exception as exc:
            cancel.set()
            state["status"] = "监听异常 · " + str(exc)
        closing.wait(0.008)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.headers.get("Host") != HOST or self.path not in (
            "/",
            "/state",
            "/catalog",
        ):
            return self.send_error(404)
        page = self.path == "/"
        if page:
            data = (
                (HERE / "observer.html")
                .read_bytes()
                .replace(b"{{PICO_PORT}}", PICO_PORT.encode())
            )
        elif self.path == "/catalog":
            with lock:
                data = json.dumps(CATALOG).encode()
        else:
            recording = recorder.status()
            with lock:
                all_names = []
                preferred = []
                supported = task_lists(all_names, preferred)
                data = json.dumps(
                    dict(
                        state,
                        recording=recording,
                        task_lists=sorted(supported),
                        preferred_task_lists=sorted(preferred),
                        all_task_lists=sorted(all_names),
                    )
                ).encode()
        self.send_response(200)
        self.send_header(
            "Content-Type", "text/html; charset=utf-8" if page else "application/json"
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(data)))
        try:
            self.end_headers()
            self.wfile.write(data)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            # A polling client can disconnect while the response is in flight.
            # POST actions may already have committed. Never replay them here.
            self.close_connection = True

    def do_POST(self):
        if (
            self.path
            not in (
                "/end-experiment",
                "/load",
                "/model",
                "/refresh",
                "/queue",
                "/deadline",
                "/record-on",
                "/record-off",
            )
            or self.headers.get("Origin") != "http://" + HOST
            or self.headers.get("Host") != HOST
        ):
            return self.send_error(403)
        if self.path == "/end-experiment":
            end_experiment()
        elif self.path == "/refresh":
            with lock:
                if state["queue"] or any(
                    state[k]
                    for k in ("ready", "loading", "running", "ending", "end_error")
                ):
                    return self.send_error(409)
                packages = discover(MODEL_DIR)
                if not packages:
                    return self.send_error(400)
                try:
                    name = VERSION if VERSION in packages else next(iter(packages))
                    select_model(name, packages)
                except (OSError, ValueError, TypeError, KeyError):
                    return self.send_error(400)
        elif self.path == "/model":
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 256:
                    raise ValueError
                name = json.loads(self.rfile.read(size))["model"]
                with lock:
                    if state["queue"] or any(
                        state[k]
                        for k in ("ready", "loading", "running", "ending", "end_error")
                    ):
                        return self.send_error(409)
                    select_model(name)
            except (OSError, ValueError, KeyError, TypeError):
                return self.send_error(400)
        elif self.path == "/deadline":
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 64:
                    raise ValueError
                seconds = json.loads(self.rfile.read(size))
                if type(seconds) is not int or seconds not in (6, 12, 24, 48):
                    raise ValueError
            except ValueError:
                return self.send_error(400)
            with lock:
                if not state["loop"] or state["running"] or state["ending"]:
                    return self.send_error(409)
                state["loop_timeout_s"] = seconds
        elif self.path in ("/record-on", "/record-off"):
            with lock:
                if state["running"] or state["ending"]:
                    return self.send_error(409)
                enabled = self.path == "/record-on"
                if not enabled:
                    recorder.stop()
                state["record_enabled"] = enabled
        elif self.path == "/queue":
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 4 * 1024 * 1024:
                    raise ValueError
                change = json.loads(self.rfile.read(size))
                if not isinstance(change, dict):
                    raise ValueError
                with lock:
                    if (
                        state["running"]
                        or state["ending"]
                        or change["revision"] != state["revision"]
                    ):
                        return self.send_error(409)
                    edit_queue(change)
            except (
                KeyError,
                ValueError,
                TypeError,
                AttributeError,
                OSError,
                RecursionError,
            ):
                return self.send_error(400)
        with lock:
            if self.path == "/load" and not (
                state["loading"]
                or state["ready"]
                or state["ending"]
                or state["end_error"]
            ):
                state.update(loading=True, output=None, status="正在加载模型")
                threading.Thread(target=load, daemon=True).start()
        self.path = "/state"
        self.do_GET()


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    if os.name == "nt":
        threading.Thread(target=monitor, daemon=True).start()
    print("Valorant Agent Console  http://" + HOST, flush=True)
    if os.environ.get("VA_NO_BROWSER") != "1":
        webbrowser.open("http://" + HOST)
    try:
        server.serve_forever(poll_interval=0.1)
    finally:
        closing.set()
        cancel.set()
        if worker:
            worker.join()
        recorder.stop()
        server.server_close()
