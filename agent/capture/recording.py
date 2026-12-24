"""One game-window video and timestamped task log per recording."""

import json
import threading
import time
from datetime import datetime
import cv2
import numpy as np


class TaskLog:
    def __init__(self, folder):
        self.on_rgb = None
        self.folder = folder
        index = 1
        while True:
            try:
                self.folder.mkdir(parents=True)
                break
            except FileExistsError:
                index += 1
                self.folder = folder.with_name(f"{folder.name}_{index}")
        self.started = time.monotonic()
        self.data = dict(model=folder.parent.name, tasks=[], source="log_only")

    def elapsed(self):
        return round(time.monotonic() - self.started, 4)

    def save(self):
        tmp = self.folder / "result.json.tmp"
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), "utf8")
        tmp.replace(self.folder / "result.json")

    def publish(self, frame, now):
        sink = self.on_rgb
        if sink is not None:
            small = cv2.resize(
                frame.frame_buffer,
                getattr(sink, "scene_size", None) or (256, 144),
                interpolation=cv2.INTER_AREA,
            )
            rgb = cv2.cvtColor(small, cv2.COLOR_BGRA2RGB)
            if getattr(sink, "wants_minimap", False) is True:
                frame_bgra = frame.frame_buffer
                side = round(frame_bgra.shape[0] * 0.43)
                crop = cv2.resize(
                    frame_bgra[:side, :side], (384, 384), interpolation=cv2.INTER_CUBIC
                )
                sink(now, rgb, cv2.cvtColor(crop, cv2.COLOR_BGRA2BGR))
            else:
                sink(now, rgb)

    def start_capture(self, hwnd):
        from agent.capture.capture_process import WindowStream

        return WindowStream(hwnd, self.publish, self.data)


class Recording(TaskLog):
    fps = 15

    def __init__(self, folder, hwnd, first):
        super().__init__(folder)
        self.hwnd = hwnd
        self.done = threading.Event()
        self.latest = cv2.cvtColor(np.asarray(first), cv2.COLOR_RGB2BGR)
        self.size = first.size
        self.data = dict(
            model=folder.parent.name, fps=self.fps, tasks=[], source="window"
        )
        self.writer = cv2.VideoWriter(
            str(self.folder / "screen.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            self.size,
        )
        if not self.writer.isOpened():
            raise RuntimeError("Cannot start video recording")
        self.writer.write(self.latest)
        self.worker = threading.Thread(target=self.movie, daemon=True)
        self.worker.start()

    def publish(self, frame, now):
        if self.done.is_set():
            return
        # Only the video encoder is rate limited. Inference sees all source frames.
        super().publish(frame, now)
        if now - getattr(self, "last_video", 0) < 0.045:
            return
        self.last_video = now
        image = cv2.cvtColor(frame.frame_buffer, cv2.COLOR_BGRA2BGR)
        if (frame.width, frame.height) != self.size:
            image = cv2.resize(image, self.size)
        self.latest = image
        self.data["last_window_frame_s"] = now - self.started

    def movie(self):
        control = None
        try:
            control = self.start_capture(self.hwnd)
            count = 1
            while not self.done.wait(max(0, count / self.fps - self.elapsed())):
                self.writer.write(self.latest)
                count += 1
        except Exception as exc:
            self.data["video_error"] = str(exc)
        finally:
            self.writer.release()
            if control:
                control.stop()

    def finish(self):
        self.data["duration_s"] = self.elapsed()
        self.done.set()
        self.worker.join()
        if "last_window_frame_s" not in self.data:
            self.data.setdefault("video_error", "No game frames received")
        self.save()


class Recorder:
    def __init__(self):
        self.current = None
        self.folder = ""
        self.lock = threading.RLock()
        self.message = "Auto-record on first execution"

    def log_only(self, root):
        with self.lock:
            log = TaskLog(root / datetime.now().strftime("%Y%m%d_%H%M%S"))
            self.folder = str(log.folder.resolve())
            self.message = "Task logs only"
            return log

    def begin(self, root, hwnd, first):
        with self.lock:
            if not self.current:
                self.current = Recording(
                    root / datetime.now().strftime("%Y%m%d_%H%M%S"), hwnd, first
                )
            if self.current.hwnd != hwnd:
                raise RuntimeError("Window changed, stop the previous recording")
            return self.current

    def status(self):
        with self.lock:
            rec = self.current
            if not rec:
                return dict(active=False, text=self.message, folder=self.folder)
            seconds = int(rec.elapsed())
            note = rec.data.get("video_error", "")
            if not note and seconds - rec.data.get("last_window_frame_s", 0) > 3:
                note = "Stale capture"
            return dict(
                active=True,
                folder=str(rec.folder.absolute()),
                text=f"Recording {seconds//60:02}:{seconds%60:02}  {note}",
            )

    def stop(self):
        with self.lock:
            rec = self.current
            if rec:
                rec.finish()
                self.current = None
                self.message = rec.data.get("video_error", "Saved")
                self.folder = str(rec.folder.resolve())


recorder = Recorder()
