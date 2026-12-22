"""Python side of the weight file format (see weight-format/include/nc/weights.hpp)."""
import struct

import numpy as np

MAGIC = b"NCWEIGHT"
TRANSFORMER, GRU = 1, 2
_MASK = (1 << 64) - 1


def fnv1a64(data: bytes) -> int:
    h = 14695981039346656037
    for b in data:
        h = ((h ^ b) * 1099511628211) & _MASK
    return h


def tensor_hash(arr) -> int:
    return fnv1a64(np.ascontiguousarray(arr, dtype="<f4").tobytes())


def write_weights(path, meta, tensors):
    """meta: dict with model_type, d_model, n_layers, n_heads, d_ff, window, gru_hidden, vocab (4),
    y_mean, y_std, ret_edges, size_edges, dt_edges. tensors: name -> array (stored as float32)."""
    names = sorted(tensors)
    b = bytearray(MAGIC)
    b += struct.pack("<8I", 1, meta["model_type"], meta["d_model"], meta["n_layers"], meta["n_heads"],
                     meta["d_ff"], meta["window"], meta["gru_hidden"])
    b += struct.pack("<4I", *meta["vocab"])
    b += struct.pack("<5I", len(meta["y_mean"]), len(meta["ret_edges"]), len(meta["size_edges"]),
                     len(meta["dt_edges"]), len(names))
    for key in ("y_mean", "y_std", "ret_edges", "size_edges", "dt_edges"):
        b += np.asarray(meta[key], dtype="<f8").tobytes()
    table_end = len(b) + 68 * len(names)
    offsets, cur = [], (table_end + 63) // 64 * 64
    arrs = [np.ascontiguousarray(tensors[n], dtype="<f4") for n in names]
    for a in arrs:
        offsets.append(cur)
        cur = (cur + a.nbytes + 63) // 64 * 64
    for n, a, off in zip(names, arrs, offsets):
        nb = n.encode()
        if len(nb) >= 32:
            raise ValueError(f"tensor name too long: {n}")
        dims = list(a.shape) + [0] * (4 - a.ndim)
        b += nb.ljust(32, b"\0") + struct.pack("<5I", a.ndim, *dims) + struct.pack("<QQ", off, a.nbytes)
    for a, off in zip(arrs, offsets):
        b += b"\0" * (off - len(b))
        b += a.tobytes()
    b += b"\0" * ((-len(b)) % 64)
    b += struct.pack("<Q", fnv1a64(bytes(b)))
    with open(path, "wb") as f:
        f.write(b)


def read_weights(path):
    """Returns (meta, tensors). Raises ValueError if the file is not valid."""
    with open(path, "rb") as f:
        buf = f.read()
    if len(buf) < 16 or buf[:8] != MAGIC:
        raise ValueError("bad magic")
    if struct.unpack("<Q", buf[-8:])[0] != fnv1a64(buf[:-8]):
        raise ValueError("checksum mismatch")
    (version, mtype, d, nl, nh, ff, win, gh) = struct.unpack_from("<8I", buf, 8)
    vocab = struct.unpack_from("<4I", buf, 40)
    nt, nr, ns, nd, ntens = struct.unpack_from("<5I", buf, 56)
    if version != 1:
        raise ValueError("unsupported version")
    pos = 76

    def f64(n):
        nonlocal pos
        a = np.frombuffer(buf, dtype="<f8", count=n, offset=pos).copy()
        pos += 8 * n
        return a

    meta = {"model_type": mtype, "d_model": d, "n_layers": nl, "n_heads": nh, "d_ff": ff, "window": win,
            "gru_hidden": gh, "vocab": list(vocab), "y_mean": f64(nt), "y_std": f64(nt),
            "ret_edges": f64(nr), "size_edges": f64(ns), "dt_edges": f64(nd)}
    tensors = {}
    for _ in range(ntens):
        name = buf[pos:pos + 32].split(b"\0")[0].decode()
        ndim, *dims = struct.unpack_from("<5I", buf, pos + 32)
        off, nbytes = struct.unpack_from("<QQ", buf, pos + 52)
        pos += 68
        shape = tuple(dims[:ndim])
        if int(np.prod(shape)) * 4 != nbytes or off + nbytes > len(buf) - 8:
            raise ValueError(f"bad tensor entry: {name}")
        tensors[name] = np.frombuffer(buf, dtype="<f4", count=nbytes // 4, offset=off).reshape(shape).copy()
    return meta, tensors


def dump_lines(meta, tensors):
    """The same text nc_weights_dump prints, so the two programs can be compared line by line."""
    m = meta
    out = [f"version=1 type={m['model_type']} d={m['d_model']} layers={m['n_layers']} heads={m['n_heads']} "
           f"ff={m['d_ff']} window={m['window']} gru={m['gru_hidden']} vocab={','.join(map(str, m['vocab']))}",
           f"targets={len(m['y_mean'])} edges={len(m['ret_edges'])},{len(m['size_edges'])},{len(m['dt_edges'])}"]
    first = lambda a: float(a[0]) if len(a) else 0.0  # noqa: E731
    out.append("ymean0=%.17g ystd0=%.17g ret0=%.17g size0=%.17g dt0=%.17g" % (
        m["y_mean"][0], m["y_std"][0], first(m["ret_edges"]), first(m["size_edges"]), first(m["dt_edges"])))
    for n in sorted(tensors):
        a = tensors[n]
        out.append(f"tensor {n} dims={'x'.join(map(str, a.shape))} fnv={tensor_hash(a):016x}")
    return out
