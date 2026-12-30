"""Run from the repository root with python -m unittest discover -s tests."""

import hashlib
import json
import os
import sys
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from agent import runtime
from agent.capture.recording import TaskLog
from agent.execution import protocol
from agent.execution.pico_io import PicoExecutor
from agent.va.model_catalog import discover, read_package
from agent.va.observer_policy import load_policy
from agent.va.recurrent_policy import Predictor
from utils import task_codec, trial_goals

KEYS = [
    "W",
    "A",
    "S",
    "D",
    "one",
    "two",
    "three",
    "four",
    "G",
    "F",
    "Shift",
    "Space",
    "Ctrl",
]
GOAL = [9, 153, 0, 0, 0, 0, 0]
OTHER = [10, 153, 0, 0, 0, 0, 0]


class Fixture(torch.nn.Module):
    """Synthetic shape, input history and termination fixture."""

    def forward(self, rgb, goal, previous, state):
        torch._assert(rgb.shape == [1, 216, 384, 3], "Invalid observation shape")
        torch._assert(rgb.dtype == torch.uint8, "Invalid observation dtype")
        torch._assert(goal.shape == [1, 7], "Invalid goal shape")
        torch._assert(goal.dtype == torch.long, "Invalid goal dtype")
        torch._assert(previous.shape == [1, 15], "Invalid previous action")
        torch._assert(state.shape == [1, 1, 128], "Invalid hidden state")
        y = previous.new_zeros(1, 18)
        y[0, 0] = rgb[0, 0, 0, 0].float() - rgb[0, 0, 0, 2].float()
        y[0, 4] = 1.0 - state[0, 0, 0]
        y[0, 8] = previous[0, 4]
        y[0, 9] = goal[0, 0].float()
        y[0, 13] = torch.asinh(torch.tensor(0.5))
        y[0, 14] = -previous[0, 13]
        y[0, 15] = 1.0
        y[0, 16] = state[0, 0, 0]
        return y, state + 1


class Stream:
    """Feed BGRA observations through the normal runtime capture transform."""

    def __init__(self, log):
        self.closed = threading.Event()
        frame = np.zeros((360, 640, 4), np.uint8)
        frame[:, :, 2] = 255

        def publish():
            while not self.closed.wait(0.004):
                log.publish(
                    SimpleNamespace(frame_buffer=frame, height=360, width=640),
                    time.monotonic(),
                )

        self.worker = threading.Thread(target=publish, daemon=True)
        self.worker.start()

    def stop(self):
        self.closed.set()
        self.worker.join(timeout=1)


class RecurrentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = torch.jit.script(Fixture())

    def setUp(self):
        temporary = Path(__file__).resolve().parents[2] / "others" / "temp"
        temporary.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=temporary)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model = self.root / "trial"
        self.model.mkdir()
        path = self.model / "policy.pt"
        self.fixture.save(str(path))
        self.metadata = dict(
            protocol="recurrent_v1",
            goal_version="goal_v1_trial",
            keys=KEYS,
            hidden_size=128,
            frame_size=[384, 216],
            step_ms=50,
            sensitivity=0.3,
            mouse_scale=9.0,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        self.set_manifest()
        self.goals = {"first": GOAL, "second": OTHER}
        (self.model / "goals.json").write_text(json.dumps(self.goals))
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for k in ("VA_SHADOW", "VA_MOUSE_SENSITIVITY"):
            os.environ.pop(k, None)
        cpu = patch("torch.cuda.is_available", return_value=False)
        cpu.start()
        self.addCleanup(cpu.stop)
        self.image = np.zeros((216, 384, 3), dtype=np.uint8)

    def set_manifest(self, **updates):
        (self.model / "model.json").write_text(
            json.dumps(dict(self.metadata, **updates))
        )

    def test_localized_selection_and_export_aliases(self):
        from scripts.agent import selection

        self.assertEqual(set(selection.NAMES), set(selection.TASKS))
        for key, values in selection.options(trial_goals.FIELDS).items():
            labels = selection.NAMES if key == "task_id" else selection.TEXT
            for value in values:
                self.assertRegex(labels.get(value, value), r"[\u4e00-\u9fff]")
        aliases = selection.CATALOG["item_aliases"]
        for index in trial_goals.ITEM_IDS:
            goal = trial_goals.decode([9, index, 0, 0, 0, 0, 0])
            title = selection.describe(goal, trial_goals)["title"]
            self.assertNotRegex(title, r"[a-zA-Z]")
            item = goal["params"]["item_id"]
            goal["params"]["item_id"] = aliases.get(item, item)
            self.assertEqual(trial_goals.encode(goal)[1], index)

    def test_vocabulary_isolated(self):
        frozen = [6, 0, 0, 0, 0, 0, 0]
        self.assertEqual(trial_goals.decode(frozen), task_codec.decode(frozen))
        for item in [2, 22, 153, 154, 155]:
            row = [9, item, 0, 0, 0, 0, 0]
            self.assertEqual(trial_goals.encode(trial_goals.decode(row)), row)
            with self.assertRaises(ValueError):
                task_codec.decode(row)
        for item in (7, 8, 9, 23):
            with self.assertRaises(ValueError):
                trial_goals.decode([9, item, 0, 0, 0, 0, 0])
            with self.assertRaises(ValueError):
                trial_goals.encode({
                    "task_id": "acquire",
                    "params": {"item_id": trial_goals.FIELDS["item_id"][item]},
                })
        self.assertEqual(len(task_codec.VOCAB["fields"]["task_id"]), 9)
        self.assertEqual(len(task_codec.VOCAB["fields"]["item_id"]), 153)
        for row in [
            [9, 1, 0, 0, 0, 0, 0],
            [9, 22, 1, 0, 0, 0, 0],
            [9, 22, 0, False, 0, 0, 0],
            [9, 23, 0, 0, 0, 0, 0],
            [1, 153, 2, 0, 0, 0, 0],
            [10, -1, 0, 0, 0, 0, 0],
            [11, 154, 0, 0, 0, 0, 0],
        ]:
            with self.assertRaises(ValueError):
                trial_goals.decode(row)
        self.assertEqual(read_package(self.model).choices[0], trial_goals.decode(GOAL))

    def test_discovery_and_manifest(self):
        legacy = self.root / "a"
        legacy.mkdir()
        (legacy / "policy.pt").write_bytes(b"test")
        (legacy / "goals.json").write_text(json.dumps({"first": [6, 0, 0, 0, 0, 0, 0]}))
        self.assertEqual(list(discover(self.root)), ["a", "trial"])
        for invalid in [
            dict(protocol="invalid"),
            dict(goal_version="goal_v1"),
            dict(sha256=None),
            dict(keys=[]),
            dict(keys=[*KEYS, "G"]),
            dict(keys=["F12"]),
            dict(step_ms=False),
            dict(frame_size=[0, 21]),
            dict(hidden_size=-1),
            dict(sensitivity=float("nan")),
            dict(mouse_scale=0),
            dict(shadow_only="false"),
            dict(sequences=[{"names": ["first", "second"], "ids": GOAL}]),
        ]:
            self.set_manifest(**invalid)
            with self.assertRaises(ValueError, msg=str(invalid)):
                read_package(self.model)
        self.set_manifest(sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_policy(self.model)

    def test_controls_reset_and_sensitivity(self):
        policy = load_policy(self.model)
        self.assertEqual(policy.period, 0.05)
        first = policy(self.image, GOAL)
        self.assertEqual(first["parts"][0]["keys"], ["one", "F"])
        self.assertEqual(first["parts"][0]["delta"], [15, 0])
        second = policy(self.image, GOAL)
        self.assertEqual(second["parts"][0]["keys"], ["G", "F"])
        self.assertEqual(second["parts"][0]["delta"], [15, -15])
        self.assertEqual(policy(self.image, GOAL)["op"], "done")
        self.assertEqual(policy(self.image, GOAL), first)
        self.assertEqual(policy(self.image, OTHER)["parts"], first["parts"])
        with self.assertRaises(ValueError):
            policy(self.image, [9, 154, 0, 0, 0, 0, 0])
        with self.assertRaises(ValueError):
            policy(self.image[:, :-1], GOAL)
        os.environ["VA_MOUSE_SENSITIVITY"] = "0.15"
        self.assertEqual(
            load_policy(self.model)(self.image, GOAL)["parts"][0]["delta"], [30, 0]
        )
        os.environ["VA_MOUSE_SENSITIVITY"] = "0"
        with self.assertRaises(ValueError):
            load_policy(self.model)

    def test_output_checks(self):
        def invoke(raw, state):
            return Predictor(read_package(self.model), lambda *_: (raw, state), "cpu")(
                self.image, GOAL
            )

        ok = torch.zeros(1, 18)
        hidden = torch.zeros(1, 1, 128)
        for raw, state in [
            (ok[:, :-1], hidden),
            (ok, hidden[:, :, :-1]),
            (ok.double(), hidden),
            (ok, hidden.double()),
            (ok + float("nan"), hidden),
            (ok, hidden + float("inf")),
            (ok + 20, hidden),
        ]:
            with self.assertRaises(ValueError):
                invoke(raw, state)
        for i, op in ((16, "done"), (17, "failed")):
            raw = ok + 1
            raw[:, i] = 2
            result = invoke(raw, hidden)
            self.assertEqual((result["op"], result["parts"]), (op, []))

    def test_pico_key_mapping(self):
        board = PicoExecutor(Mock(), protocol)
        board.request = Mock()
        for key in KEYS:
            board.send_key(key, True)
            board.send_key(key, False)
        mapping = {k: str(i + 1) for i, k in enumerate(KEYS[4:8])}
        frames = [
            encode(mapping.get(k, k))
            for k in KEYS
            for encode in (protocol.encode_key_down, protocol.encode_key_up)
        ]
        self.assertEqual([c.args[0] for c in board.request.call_args_list], frames)

    def exercise(self, *, failure=False, interrupt=False, record=False):
        self.set_manifest(shadow_only=False)
        log_root = self.root / "run"
        device = Mock()
        device.__exit__ = Mock()
        user = Mock()
        user.GetForegroundWindow.return_value = 4
        real_session = runtime.session

        def run(_folder, *args):
            return real_session(log_root, *args)

        def capture(log, hwnd):
            return Stream(log)

        with (
            patch.object(runtime.repo_snapshot, "snapshot", return_value=None),
            patch.object(runtime, "session", run),
            patch.object(runtime, "bounds", return_value=(0, 0, 640, 360)),
            patch.object(runtime, "capture", return_value=Image.new("RGB", (640, 360))),
            patch.object(TaskLog, "start_capture", capture),
            patch.object(PicoExecutor, "open", return_value=device) as open_device,
        ):
            execute = runtime.prepare(self.model, user)
            self.addCleanup(execute.close)
            self.addCleanup(runtime.recorder.stop)
            job = dict(record=record, execute=True, goal_ids=GOAL, loop_timeout_s=3)
            if interrupt or failure:
                policy = Predictor.__call__

                def event(_predictor, rgb, goal):
                    if failure:
                        return dict(op="failed", parts=[])
                    user.GetForegroundWindow.return_value = 3
                    return policy(_predictor, rgb, goal)

                with patch.object(Predictor, "__call__", event):
                    if interrupt:
                        with self.assertRaises(InterruptedError):
                            execute(job, 4, threading.Event())
                    else:
                        execute(job, 4, threading.Event())
            else:
                result = execute(job, 4, threading.Event())
                self.assertEqual(result["count"], 3)
            open_device.assert_called_once()
            device.__exit__.assert_called_once()
        runtime.recorder.stop()
        log = next(log_root.glob("*/result.json"))
        record = json.loads(log.read_text())["tasks"][0]
        if record["record"]:
            self.assertTrue((log.parent / "screen.mp4").is_file())
            rgb = np.load(log.parent / record["input_trace"], allow_pickle=False)
            self.assertEqual(rgb.shape, (3, 216, 384, 3))
            self.assertTrue((rgb == [255, 0, 0]).all())
            replay = load_policy(self.model)
            for frame, plan in zip(rgb, record["plans"], strict=True):
                step = replay(frame, GOAL)
                self.assertEqual(step["op"], plan["op"])
                self.assertEqual(step["raw"], plan["raw"])
                for predicted, logged in zip(step["parts"], plan["parts"], strict=True):
                    self.assertEqual(predicted, {k: logged[k] for k in predicted})
        else:
            self.assertNotIn("input_trace", record)
        self.assertEqual(record["goal_ids"], GOAL)
        self.assertEqual(record["goal_version"], trial_goals.VERSION)
        self.assertNotIn("goal_v1", record)
        self.assertEqual(record["step_ms"], 50)
        self.assertEqual(record["keys"], KEYS)
        self.assertTrue(record["execute"])
        if interrupt or failure:
            self.assertFalse(record["events"])
            self.assertEqual(
                record["termination"], "interrupted" if interrupt else "model_failed"
            )
            device.send_key.assert_not_called()
            return
        self.assertEqual(record["termination"], "model_done")
        plans = record["plans"]
        self.assertEqual(plans[0]["parts"][0]["keys"], ["W", "one", "F"])
        self.assertEqual(plans[1]["parts"][0]["keys"], ["W", "G", "F"])
        self.assertEqual(plans[2]["parts"], [])
        self.assertEqual(len(record["events"]), 2)
        self.assertIn("dispatch_s", plans[0]["parts"][0])
        self.assertEqual(
            [c.args for c in device.send_key.call_args_list],
            [("F", True), ("W", True), ("one", True), ("one", False), ("G", True)],
        )

    def test_console_roundtrip(self):
        from importlib.util import module_from_spec, spec_from_file_location

        (self.root / "lists").mkdir()
        legacy = self.root / "a"
        legacy.mkdir()
        (legacy / "policy.pt").write_bytes(b"test")
        (legacy / "goals.json").write_text(json.dumps({"first": [6, 0, 0, 0, 0, 0, 0]}))
        path = Path(__file__).resolve().parents[1] / "scripts/agent/observer.py"
        spec = spec_from_file_location("test_console", path)
        app = module_from_spec(spec)
        env = {
            "VA_MODEL_DIR": str(self.root),
            "VA_TASK_LIST_DIR": str(self.root / "lists"),
        }
        with patch.dict(os.environ, env), patch.object(sys, "path", sys.path.copy()):
            spec.loader.exec_module(app)
        self.assertEqual(app.VERSION, "a")
        self.assertEqual(app.CATALOG["model"], "a")
        self.assertEqual(len(app.CATALOG["vocab"]["item_id"]), 153)
        goal = trial_goals.decode(GOAL)
        with self.assertRaises(ValueError):
            app.queue_entry(goal)
        app.select_model("trial")
        self.assertEqual(app.CATALOG["tasks"], ["acquire", "release"])
        self.assertEqual(app.CATALOG["fields"]["acquire"], ["item_id"])
        self.assertEqual(
            app.CATALOG["vocab"]["item_id"][GOAL[1]], goal["params"]["item_id"]
        )
        self.assertEqual(app.CATALOG["model"], "trial")
        for unsupported in [
            trial_goals.decode([9, 154, 0, 0, 0, 0, 0]),
            dict(goal, evidence="unknown"),
            dict(goal, params=dict(goal["params"], extra=True)),
            [goal, goal],
        ]:
            with self.assertRaises(ValueError):
                app.queue_entry(unsupported)
        app.edit_queue(dict(action="add", goal=goal))
        self.assertEqual(app.state["queue"][0]["ids"], GOAL)
        payload = dict(format="test_va.queue.v1", tasks=[goal, trial_goals.decode(OTHER)])
        app.edit_queue(dict(action="restore", list=payload))
        self.assertEqual([r["ids"] for r in app.state["queue"]], [GOAL, OTHER])
        app.state["ready"] = True
        app.infer = Mock(return_value=dict(termination="model_failed", loop=True))
        app.handle("F8", 4)
        app.worker.join(2)
        self.assertTrue(app.infer.call_args.args[0]["execute"])
        self.assertEqual(app.state["cursor"], 0)
        app.infer.return_value = dict(termination="model_done", loop=True)
        app.handle("F8", 4)
        app.worker.join(2)
        self.assertEqual(app.state["cursor"], 1)
        self.assertEqual(len(app.state["queue"]), 2)
        app.select_model("a")
        self.assertEqual(app.CATALOG["model"], "a")
        self.assertEqual(len(app.CATALOG["vocab"]["item_id"]), 153)

    def test_replay_packages_cannot_open_a_device(self):
        with patch.object(PicoExecutor, "open") as device:
            for options in ({}, {"shadow_only": True}, {"shadow_only": False}):
                self.set_manifest(**options)
                if options.get("shadow_only") is False:
                    os.environ["VA_SHADOW"] = "1"
                with self.assertRaisesRegex(ValueError, "offline"):
                    runtime.prepare(self.model, Mock())
            device.assert_not_called()

    def test_recorded_dispatch_roundtrip(self):
        self.exercise(record=True)

    def test_mock_dispatch(self):
        self.exercise()

    def test_failed_terminal(self):
        self.exercise(failure=True)

    def test_focus_loss(self):
        self.exercise(interrupt=True)


if __name__ == "__main__":
    unittest.main()
