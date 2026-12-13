"""Check the reference training/validation arrays before starting a run."""
import hashlib
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as z:
        for key in sorted(z.files):
            a = np.ascontiguousarray(z[key])
            h.update(repr((key, a.dtype.str, a.shape)).encode())
            h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def verify_inputs(train, val):
    for path, expected in ((train, "7d4539d66d7ba4f6c2534e432149a6c2c290f458fcb9fb3e0471fd1d01a150d3"), (val, "384e1685a645704b355753f90b200e9377911fb7186155f52be8aa5e03c941c0")):
        if digest(path) != expected:
            raise ValueError(f"Array mismatch in {path}. Check the data archive and preprocessing versions.")
