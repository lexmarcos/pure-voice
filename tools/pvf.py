"""Writer for the .pvf container (src/pvf.h): writer = Pvf(); writer.add(name, array, dtype); writer.save(path)."""
import struct
from pathlib import Path

import numpy as np

DT = {"f32": (0, np.float32), "f16": (1, np.float16), "i8": (2, np.int8), "u8": (3, np.uint8),
      "i32": (7, np.int32), "i64": (8, np.int64), "f64": (9, np.float64)}
ALIGN = 256


class Pvf:
    def __init__(self):
        self.T = []

    def add(self, name, arr, dt):
        assert len(name.encode()) < 56, name
        assert name not in {n for n, _, _ in self.T}, name
        arr = np.ascontiguousarray(np.asarray(arr).astype(DT[dt][1]))
        assert arr.ndim <= 4, (name, arr.shape)
        self.T.append((name, dt, arr))

    def add_bytes(self, name, b):
        self.add(name, np.frombuffer(bytes(b), np.uint8), "u8")

    def save(self, path):
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        head = 16 + len(self.T) * 96
        off = (head + ALIGN - 1) // ALIGN * ALIGN
        table, offs = b"", []
        for name, dt, arr in self.T:
            shape = list(arr.shape) + [1] * (4 - arr.ndim)
            table += struct.pack("<56sII4IQQ", name.encode(), DT[dt][0], arr.ndim, *shape, off, arr.nbytes)
            offs.append(off)
            off = (off + arr.nbytes + ALIGN - 1) // ALIGN * ALIGN
        with open(out, "wb") as f:
            f.write(struct.pack("<4sIII", b"PVF1", 1, len(self.T), 0) + table)
            for (name, dt, arr), o in zip(self.T, offs):
                f.seek(o)
                f.write(arr.tobytes())
            f.truncate(off)
        return off
