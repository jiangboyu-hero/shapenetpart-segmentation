"""Recompute paired results from the per-object archive using only NumPy."""

import argparse
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results" / "objects.npz"
CASES = ("clean", "so3_42", "so3_314", "so3_2718", "so3_normals")
METHODS = (
    "DOD",
    "same",
    "mirror",
    "single_frame",
    "inv4",
    "inv12",
    "restore",
    "pose_mean",
    "xyz40",
    "hard_original",
    "automatic",
)


def aggregate(u, correct, c):
    return 100 * np.array(
        [
            u.mean(),
            (np.bincount(c, weights=u) / np.bincount(c)).mean(),
            correct.mean() / 1024,
        ]
    )


def interval(u, c):
    """Stratify by category, resampling objects after averaging repeated rotations."""
    gen = np.random.default_rng(42)
    groups = [u[c == j] for j in range(16)]
    vals = np.empty((5000, 2))
    for i in range(0, 5000, 128):
        n = min(128, 5000 - i)
        means = np.stack(
            [g[gen.integers(len(g), size=(n, len(g)))].mean(1) for g in groups]
        )
        vals[i : i + n, 0] = np.average(means, axis=0, weights=[len(g) for g in groups])
        vals[i : i + n, 1] = means.mean(0)
    return np.percentile(vals * 100, [2.5, 97.5], axis=0).T


def read(path=ARCHIVE):
    with np.load(path, allow_pickle=False) as z:
        if tuple(z["cases"]) != CASES or tuple(z["methods"]) != METHODS:
            raise ValueError("Incompatible archive")
        u, t, c = z["iou"], z["correct"], z["categories"]
    if (
        u.shape != t.shape
        or u.shape != (len(CASES), len(METHODS), 2874)
        or c.shape != (2874,)
        or not np.array_equal(np.unique(c), np.arange(16))
        or not ((u >= 0) & (u <= 1) & (t >= 0) & (t <= 1024)).all()
    ):
        raise ValueError("Incomplete or invalid results")
    return u, t, c


def summarize(path=ARCHIVE):
    u, t, c = read(path)
    archive = (
        json.loads((HERE / "results" / "metrics.json").read_text())
        if path == ARCHIVE
        else None
    )
    a, b = METHODS.index("automatic"), METHODS.index("DOD")
    print("Condition / method       Instance     Class    Accuracy   (%)")
    for i, case in enumerate(CASES):
        for j, k in enumerate(METHODS):
            v = aggregate(u[i, j], t[i, j], c)
            if archive is not None:
                np.testing.assert_allclose(
                    v, archive[case]["metrics"][k], atol=1e-9, rtol=0
                )
            if i == 0 or j in (a, b):
                print(f"{case + '/' + k:23}", " ".join(f"{x:9.4f}" for x in v))
    print("\nMean over rotations 42, 314, 2718 (no supplied normals)")
    avg = u[1:4].mean(0)
    for j, k in enumerate(METHODS):
        v = aggregate(avg[j], t[1:4, j].mean(0), c)
        print(f"{k:23}", " ".join(f"{x:9.4f}" for x in v))
    with np.load(path) as z:
        gate = z["gate"]
    if gate.shape != (len(CASES), len(c)) or not np.isfinite(gate).all():
        raise ValueError("Invalid routing scores")
    w = np.clip((5.5 - gate) / 6, 0, 1)
    print("Average weight of xyz40", dict(zip(CASES, w.mean(1).round(5).tolist())))
    print("Net correct points on clean", int(t[0, a].sum()) - int(t[0, b].sum()))
    print("\n95% paired intervals, rows = Instance / Class")
    for name, d in [
        ("automatic rotated (%)", avg[a]),
        ("clean: automatic - DOD (pp)", u[0, a] - u[0, b]),
        ("rotated: automatic - DOD (pp)", avg[a] - avg[b]),
        (
            "rotated: xyz40 - inv12 (pp)",
            avg[METHODS.index("xyz40")] - avg[METHODS.index("inv12")],
        ),
        ("rotated: automatic - inv12 (pp)", avg[a] - avg[METHODS.index("inv12")]),
    ]:
        print(name, interval(d, c).round(4).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    summarize(p.parse_args().archive)
