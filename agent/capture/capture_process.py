"""One native Windows Graphics Capture session per disposable process."""

import mmap
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import uuid
import numpy as np

CAPACITY = 4096 * 2160 * 4


def serve(hwnd, name):
    import ctypes

    ctypes.windll.kernel32.SetErrorMode(3)
    from windows_capture import WindowsCapture

    buf = mmap.mmap(-1, CAPACITY, tagname=name)
    source = WindowsCapture(window_hwnd=hwnd, cursor_capture=True)
    available = threading.Event()
    available.set()

    @source.event
    def on_frame_arrived(frame, control):
        if not available.is_set():
            return
        stamp = time.monotonic()
        pixels = frame.frame_buffer
        h, w, channels = pixels.shape
        if channels != 4 or pixels.nbytes > CAPACITY:
            print("Unsupported frame dimensions", flush=True)
            control.stop()
            return
        available.clear()
        np.ndarray(pixels.shape, np.uint8, buffer=buf)[:] = pixels
        print(w, h, stamp, flush=True)

    @source.event
    def on_closed():
        print("Window closed", flush=True)

    control = source.start_free_threaded()
    for line in sys.stdin:
        available.set()
    control.stop()


class WindowStream:
    def __init__(self, hwnd, callback, errors):
        self.callback = callback
        self.errors = errors
        self.done = threading.Event()
        name = "Local\\TestVA_" + uuid.uuid4().hex
        self.buf = mmap.mmap(-1, CAPACITY, tagname=name)
        try:
            self.proc = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), str(hwnd), name],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except Exception:
            self.buf.close()
            raise
        self.worker = threading.Thread(target=self.read, daemon=True)
        self.worker.start()

    def read(self):
        try:
            for line in self.proc.stdout:
                if self.done.is_set():
                    return
                fields = line.decode().split()
                if len(fields) != 3:
                    raise RuntimeError(line.decode().strip())
                w, h = map(int, fields[:2])
                pixels = np.ndarray((h, w, 4), np.uint8, buffer=self.buf)
                frame = SimpleNamespace(width=w, height=h, frame_buffer=pixels)
                self.callback(frame, float(fields[2]))
                if not self.done.is_set():
                    self.proc.stdin.write(b"1\n")
                    self.proc.stdin.flush()
            code = self.proc.wait(timeout=1)
            raise RuntimeError(f"Capture process exited (0x{code & 0xffffffff:08X})")
        except Exception as exc:
            if not self.done.is_set():
                self.errors["video_error"] = str(exc)

    def stop(self):
        self.done.set()
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.worker.join()
        self.proc.stdout.close()
        self.buf.close()


if __name__ == "__main__":
    serve(int(sys.argv[1]), sys.argv[2])
