import math


def trajectory(dx, dy, seconds, tick=0.012):
    if not dx and not dy:
        return
    n = min(max(abs(dx), abs(dy)), max(1, math.ceil(seconds / tick)))
    x = y = 0
    for i in range(1, n + 1):
        a, b = round(dx * i / n), round(dy * i / n)
        yield (i - 1) * seconds / n, a - x, b - y
        x, y = a, b


from concurrent.futures import ThreadPoolExecutor
from threading import Event
import time
from agent.execution.control_protocol import dispatch


def carry(delta, residual):
    if delta * residual <= 0:
        return delta
    # Limit catch-up to one third of a fresh command.
    extra = min(abs(residual), abs(delta) // 3, 1024 - abs(delta))
    return delta + (extra if delta > 0 else -extra)


class Motion:
    def __init__(self, pico, check):
        self.pico, self.check = pico, check
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.stop = Event()
        self.pending = None

    def drain(self):
        self.stop.set()
        if self.pending is not None:
            task, self.pending = self.pending, None
            return task.result()
        return 0, 0

    def close(self):
        try:
            self.drain()
        finally:
            self.pool.shutdown()

    def submit(self, held, action):
        rx, ry = self.drain()
        self.check()
        dx, dy = map(int, action["delta"])
        if max(abs(dx), abs(dy)) > 1024:
            raise ValueError("Mouse output outside bounds")
        dispatch(self.pico, held, action, self.check, keys_only=True)
        dx, dy = carry(dx, rx), carry(dy, ry)
        self.stop.clear()
        if dx or dy:
            self.pending = self.pool.submit(
                self.send,
                dx,
                dy,
                action.setdefault("motion_packets", []),
                time.monotonic(),
            )

    def send(self, dx, dy, packets, origin):
        start = time.monotonic()
        for offset, x, y in trajectory(dx, dy, 0.08):
            delay = start + offset - time.monotonic()
            if self.stop.wait(max(0, delay)):
                break
            self.check()
            if self.stop.is_set():
                break
            sent = time.monotonic()
            self.pico.request(self.pico.protocol.encode_mouse_move(x, y))
            packets.append(
                [
                    round(1000 * (sent - origin), 3),
                    x,
                    y,
                    round(1000 * (time.monotonic() - sent), 3),
                ]
            )
            dx -= x
            dy -= y
        return dx, dy
