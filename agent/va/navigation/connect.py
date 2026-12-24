import numpy as np


def clear_entry(mask, start, end):
    # Include both neighbouring cells at grid boundaries along the segment.
    if not np.isfinite(start) or not np.isfinite(end) or abs(end - start) > 18:
        return False
    line = np.linspace(start, end, 1 + max(1, int(np.ceil(abs(end - start) * 4))))
    x, y = np.rint(line.real).astype(int), np.rint(line.imag).astype(int)
    if (
        x.min() < 0
        or y.min() < 0
        or y.max() >= mask.shape[0]
        or x.max() >= mask.shape[1]
    ):
        return False
    valid = mask[y, x].astype(bool)
    # Allow only a short leading off-mask localization error.
    first = int(valid.argmax())
    return bool(
        abs(line[first] - start) <= 2
        and valid[first:].all()
        and mask[y[first:-1], x[first + 1 :]].all()
        and mask[y[first + 1 :], x[first:-1]].all()
    )


def visible_segment(mask, start, end):
    """Require a clear line including adjacent cells at diagonal crossings."""
    line = np.linspace(start, end, 121)
    if not np.isfinite(line).all():
        return False
    x, y = np.rint(line.real).astype(int), np.rint(line.imag).astype(int)
    if (
        x.min() < 0
        or y.min() < 0
        or y.max() >= mask.shape[0]
        or x.max() >= mask.shape[1]
    ):
        return False
    return bool(
        mask[y, x].all() and mask[y[1:], x[:-1]].all() and mask[y[:-1], x[1:]].all()
    )
