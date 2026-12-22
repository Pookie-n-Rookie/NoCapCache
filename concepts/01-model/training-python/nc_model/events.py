"""Reading the binary event files written by nc_convert (see data-pipeline)."""
import os
import re
from dataclasses import dataclass

import numpy as np

HEADER_BYTES = 48
MAGIC = b"NCEVENT1"
EVENT_DTYPE = np.dtype([
    ("ts_ms", "<u8"), ("agg_id", "<u8"), ("price_e8", "<i8"), ("qty_e8", "<i8"),
    ("is_buyer_maker", "u1"), ("pad", "u1", (7,)),
])
assert EVENT_DTYPE.itemsize == 40

_NAME = re.compile(r"^(?P<sym>.+)-(?P<day>\d{4}-\d{2}-\d{2})\.nce$")


@dataclass(frozen=True)
class EventFile:
    symbol: str
    day: str
    path: str
    count: int


def read_header(path):
    with open(path, "rb") as f:
        h = f.read(HEADER_BYTES)
    if len(h) != HEADER_BYTES or h[:8] != MAGIC:
        raise ValueError(f"bad event file header: {path}")
    version, rec = np.frombuffer(h[8:16], dtype="<u4")
    count = int(np.frombuffer(h[32:40], dtype="<u8")[0])
    if version != 1 or rec != 40:
        raise ValueError(f"unsupported event file: {path}")
    if os.path.getsize(path) != HEADER_BYTES + 40 * count:
        raise ValueError(f"event file size does not match its header: {path}")
    return count


def list_files(root, days):
    """All event files under root whose day is in `days` (a collection of 'YYYY-MM-DD')."""
    out = []
    days = set(days)
    for sym in sorted(os.listdir(root)):
        d = os.path.join(root, sym)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            m = _NAME.match(name)
            if m and m.group("day") in days:
                p = os.path.join(d, name)
                out.append(EventFile(m.group("sym"), m.group("day"), p, read_header(p)))
    return out


def read_chunk(path, start, n):
    """n events starting at event index `start`."""
    a = np.fromfile(path, dtype=EVENT_DTYPE, count=n, offset=HEADER_BYTES + 40 * start)
    if len(a) != n:
        raise ValueError("short read")
    return a
