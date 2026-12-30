import ctypes as c
from ctypes import wintypes as w
import time
from pathlib import Path
from agent.capture.recording import recorder
from agent import repo_snapshot
from PIL import ImageGrab


def bounds(u, hwnd):
    rect, origin = w.RECT(), w.POINT()
    if not u.GetClientRect(w.HWND(hwnd), c.byref(rect)) or not u.ClientToScreen(
        w.HWND(hwnd), c.byref(origin)
    ):
        raise RuntimeError("Cannot read the game window")
    if min(rect.right, rect.bottom) <= 0:
        raise RuntimeError("Game window is not visible")
    return origin.x, origin.y, origin.x + rect.right, origin.y + rect.bottom


def capture(box):
    return ImageGrab.grab(bbox=box, all_screens=True).convert("RGB")


def rolling_actions(
    rec, hwnd, base, check, log, trace, predict, goal, size, minimaps=None
):
    """Consume a fresh observation after each dispatched step."""
    import threading
    from utils.va_protocol import pack_feedback

    limit = log.get("loop_timeout_s", 48)
    if type(limit) not in (int, float) or not 0 < limit <= 60:
        raise ValueError("Timeout must be in (0, 60] seconds")
    log["loop_timeout_s"] = limit
    latest = []
    cond = threading.Condition()
    log.update(
        capture_source="WindowsCapture", frame_times=[], loop_start_s=base - rec.started
    )

    def publish(now, rgb, minimap=None):
        with cond:
            if now >= base:
                latest[:] = [(now, rgb, minimap)]
                log["frame_times"].append(now - rec.started)
                cond.notify_all()

    control = None
    history = []
    prev = None

    after = base
    controls = log.get("protocol") in ("controls_v1", "recurrent_v1")
    period = log.get("step_ms", 100) / 1000
    if controls:
        predict.reset()
    publish.wants_minimap = (
        controls and getattr(predict, "wants_minimap", False) is True
    )
    publish.scene_size = getattr(predict, "scene_size", None) if controls else None
    rec.on_rgb = publish
    try:
        if rec.data["source"] == "log_only":
            control = rec.start_capture(hwnd)
        while True:
            check()
            now = time.monotonic()
            if now - base >= limit:
                raise TimeoutError("Control loop timed out")
            if rec.data.get("video_error"):
                raise RuntimeError(rec.data["video_error"])
            with cond:
                if now - (latest[0][0] if latest else base) > 1:
                    raise TimeoutError("No new capture frame")
                if not latest or latest[0][0] < after:
                    cond.wait(0.015)
                    continue
                current = latest[0]
            stamp = current[0]
            inputs = [prev or current, current]
            prev = current
            rgb = (
                current[1]
                if controls
                else pack_feedback(history, inputs[0][1], current[1])
            )
            begin = time.monotonic()
            if publish.wants_minimap:
                if current[2] is None:
                    raise RuntimeError("Missing synchronized minimap")
                options = {"minimap_bgr": current[2]}
                if getattr(predict, "wants_capture_stamp", False) is True:
                    options["stamp"] = stamp
                action = predict(rgb, goal, **options)
            else:
                action = predict(rgb, goal)
            ready = time.monotonic()
            if publish.wants_minimap and log.get("record", True):
                nav = getattr(getattr(predict, "model", None), "nav", None)
                observation = getattr(nav, "observation_log", None)
                if observation is not None:
                    action["navigation_observation"] = observation
            check()
            if ready - base >= limit:
                raise TimeoutError("Control loop timed out")
            action.update(
                time=stamp - base,
                observed=stamp - rec.started,
                history=[t - base for t, *_ in inputs],
                executed=history.copy(),
                ms=round(1000 * (ready - begin), 2),
                ready_s=ready - rec.started,
                generation=len(log["plans"]) + 1,
            )
            log["plans"].append(action)
            if log.get("record", True):
                trace.append(rgb)
                if minimaps is not None and publish.wants_minimap:
                    minimaps.append(current[2].copy())
            if action["op"] in ("done", "failed"):
                return

            def on_press(kind):
                history.append(kind)
                del history[:-3]

            for part in action["parts"]:
                if part["op"] == "move":
                    pos = part["point"]
                    part["xy"] = [
                        round(x * w / d) for x, w, d in zip(pos, size, (960, 540))
                    ]
                part.update(
                    time=stamp - base,
                    generation=action["generation"],
                    dispatch_s=time.monotonic() - rec.started,
                )
                yield part, on_press
            # Follow the model clock despite frame jitter. Never reuse an old
            # observation to catch up after a slow prediction or device receipt.
            origin = after if "step_ms" in log and stamp < after + period else stamp
            after = max(origin + period, time.monotonic())
    finally:
        rec.on_rgb = None
        if control is not None:
            control.stop()


def session(folder, job, goal, u, hwnd, cancel, predict, captured=None):
    rec = None
    log = dict(job, events=[], model=folder.name)
    if "goal_version" not in job:
        log["goal_v1"] = goal
    pico = None
    start = time.monotonic()

    def check():
        if cancel.is_set() or u.GetForegroundWindow() != hwnd or bounds(u, hwnd) != box:
            raise InterruptedError("Cancelled or game window changed")

    try:
        box = bounds(u, hwnd)
        check()
        image = capture(box)
        check()
        log["box"] = box
        rec = (
            recorder.begin(folder, hwnd, image)
            if job.get("record", True)
            else recorder.log_only(folder)
        )
        repo_snapshot.attach(rec, captured)
        folder = rec.folder
        log["start_s"] = max(0, round(start - rec.started, 4))
        components = getattr(predict, "components", None)
        if isinstance(components, dict):
            log["navigation_components"] = dict(components)
        rolling = job.get("loop", False)
        trace = []
        minimaps = [] if job.get("record", True) else None
        if rolling:
            log.update(plans=[], points=[], raw=[])
        else:
            before = time.monotonic()
            actions, log["raw"] = predict(image, goal)
            log["inference_ms"] = round((time.monotonic() - before) * 1000, 1)
            log["actions"] = actions
            log["points"] = [
                actions[i - 1]["xy"]
                for i, a in enumerate(actions)
                if a["op"] == "click"
            ]
        check()
        if job["execute"]:
            from agent.execution.pico_io import PicoExecutor

            pico = PicoExecutor.open(job.get("pico_port", "COM4"))
            target = None

            def offset():
                pos = w.POINT()
                if not u.GetCursorPos(c.byref(pos)):
                    raise RuntimeError("Cannot read cursor position")
                return target[0] - pos.x, target[1] - pos.y

            base = time.monotonic()

            from contextlib import closing, nullcontext

            stream = (
                closing(
                    rolling_actions(
                        rec,
                        hwnd,
                        base,
                        check,
                        log,
                        trace,
                        predict,
                        goal,
                        image.size,
                        minimaps,
                    )
                )
                if rolling
                else nullcontext((a, None) for a in actions)
            )
            held = set()
            motion = None
            if (
                rolling
                and log.get("protocol") == "controls_v1"
                and getattr(predict, "continuous_motion", False) is True
            ):
                from agent.execution.continuous_motion import Motion

                motion = Motion(pico, check)
            with stream as sequence, closing(motion) if motion else nullcontext():
                for action, on_press in sequence:
                    cancel.wait(max(0, base + action["time"] - time.monotonic()))
                    check()
                    op = action["op"]
                    if op == "controls":
                        from agent.execution.control_protocol import dispatch

                        if motion:
                            motion.submit(held, action)
                        else:
                            dispatch(
                                pico, held, action, check,
                                period=log.get("step_ms", 100) / 1000,
                            )
                    elif op == "move":
                        x, y = action["xy"]
                        if not (0 <= x < image.width and 0 <= y < image.height):
                            raise ValueError("Pointer target outside the window")
                        target = box[0] + int(x), box[1] + int(y)
                        if pico:
                            for _ in range(60):
                                check()
                                dx, dy = offset()
                                if max(abs(dx), abs(dy)) <= 3:
                                    break

                                def step(v):
                                    return max(-60, min(60, round(v / 3)))

                                pico.request(
                                    pico.protocol.encode_mouse_move(step(dx), step(dy))
                                )
                                cancel.wait(0.008)
                            else:
                                raise RuntimeError(
                                    "Pico missed target, click cancelled"
                                )
                    elif op in ("B", "click"):
                        if op == "click" and (
                            (not rolling and target is None)
                            or (target is not None and max(map(abs, offset())) > 4)
                        ):
                            raise RuntimeError("Unconfirmed target, click cancelled")

                        if rolling and pico:
                            cursor = w.POINT()
                            if u.GetCursorPos(c.byref(cursor)):
                                action["cursor_before_press"] = [
                                    cursor.x - box[0],
                                    cursor.y - box[1],
                                ]

                        def send(up):
                            if pico:
                                if op == "B":
                                    pico.send_key("B", not up)
                                else:
                                    pico.request(
                                        pico.protocol.encode_mouse_btn("left", not up)
                                    )

                        try:
                            send(False)
                            if on_press is not None:
                                on_press(op)
                            cancel.wait(0.035)
                        finally:
                            send(True)
                    else:
                        raise ValueError(op)
                    log["events"].append(
                        dict(
                            action,
                            elapsed=time.monotonic() - start,
                            completed_s=rec.elapsed(),
                        )
                    )

        check()
    except Exception as exc:
        log["error"] = str(exc)
        if "plans" not in log or not isinstance(exc, TimeoutError):
            raise
    finally:
        if pico:
            try:
                pico.__exit__(None, None, None)
            except Exception as exc:
                log["release_error"] = str(exc)
                cancel.set()
        if rec and log.get("plans") is not None:
            skip = getattr(cancel, "skipping", None)
            if skip is not None and skip.is_set():
                log["termination"] = "skipped"
            elif cancel.is_set():
                log["termination"] = "cancelled"
            elif log.get("error"):
                log["termination"] = (
                    "timeout"
                    if log["error"].startswith("Control loop timed out")
                    else "interrupted"
                )
            elif log["plans"] and log["plans"][-1]["op"] == "failed":
                log["termination"] = "model_failed"
            elif log["plans"] and log["plans"][-1]["op"] == "done":
                log["termination"] = "model_done"
            else:
                log["termination"] = "interrupted"
            plans = log["plans"]
            log["inference_ms"] = round(
                sum(x["ms"] for x in plans) / max(1, len(plans)), 2
            )

            def hz(ts):
                return (
                    round((len(ts) - 1) / (ts[-1] - ts[0]), 1)
                    if len(ts) > 1 and ts[-1] > ts[0]
                    else 0
                )

            log["capture_hz"] = hz(log.get("frame_times", []))
            log["observation_hz"] = hz([plan["observed"] for plan in plans])
            if trace:
                import numpy as np

                name = f"inputs_{time.monotonic_ns()}.npy"
                try:
                    np.save(rec.folder / name, np.stack(trace))
                    log["input_trace"] = name
                    if minimaps:
                        if len(minimaps) != len(trace):
                            raise ValueError("Minimap and input frame counts differ")
                        mini_name = "minimap_" + name
                        np.save(rec.folder / mini_name, np.stack(minimaps))
                        log["minimap_trace"] = mini_name
                except Exception as exc:
                    log["trace_error"] = str(exc)
        if rec:
            with recorder.lock:
                log["end_s"] = rec.elapsed()
                rec.data["tasks"].append(log)
                rec.save()
    if rolling:
        return dict(
            loop=True,
            termination=log["termination"],
            error=log.get("error"),
            capture_hz=log["capture_hz"],
            observation_hz=log["observation_hz"],
            ms=log["inference_ms"],
            events=len(log["events"]),
            count=len(plans),
            plans=plans,
            ops=[e["op"] for e in log["events"]],
        )
    moves = [a["xy"] for a in actions if a["op"] == "move"]
    return dict(
        ms=log["inference_ms"],
        events=len(log["events"]),
        point=moves[-1] if moves else None,
        points=log["points"],
        width=image.width,
        height=image.height,
        raw=log["raw"],
        ops=[a["op"] for a in actions],
    )


class _WarmPredictor:
    """Keep model warmup and all calls on the same worker across tasks."""

    def __init__(self, loader, model):
        from concurrent.futures import ThreadPoolExecutor

        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="va-policy")
        try:
            self.policy = self.pool.submit(loader, model).result()
        except BaseException:
            self.close()
            raise

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def reset(self):
        return self.pool.submit(self.policy.reset).result()

    def __call__(self, *args, **kwargs):
        return self.pool.submit(self.policy, *args, **kwargs).result()

    def close(self):
        self.pool.shutdown(wait=True)


def prepare(model, u):
    from agent.va.observer_policy import load_policy

    from agent.va.model_catalog import read_package

    package = read_package(model)
    if package.recurrent and package.recurrent.offline_only:
        raise ValueError("This package is restricted to offline replay")
    predict = (
        _WarmPredictor(load_policy, model)
        if package.recurrent or (model / "navigation.json").is_file()
        else load_policy(model)
    )

    captured = repo_snapshot.snapshot()

    def run(job, hwnd, cancel):
        protocol = package.protocol
        if package.recurrent:
            package.goal_codec.decode(job["goal_ids"])
            package.encode_group([job["goal_ids"]])
            job = dict(
                job,
                goal_version=package.goal_codec.VERSION,
                step_ms=package.recurrent.step_ms,
                sensitivity=predict.sensitivity,
                mouse_scale=predict.mouse_scale,
                frame_size=predict.scene_size,
                keys=predict.keys,
            )
        if protocol == "unified_v1":
            ids = job["goal_ids"]
            rows = ids if isinstance(ids[0], list) else [ids]
            package.encode_group(rows)
            protocol = "controls_v1" if predict.is_navigation(rows[0]) else "waypoints"
            predict.reset()
        folder = (
            Path(__file__).resolve().parents[2] / "others/experiments/va" / model.name
        )
        return session(
            folder,
            dict(job, loop=package.rolling, protocol=protocol),
            job["goal_ids"],
            u,
            hwnd,
            cancel,
            predict,
            captured,
        )

    if isinstance(predict, _WarmPredictor):
        run.close = predict.close
    return run
