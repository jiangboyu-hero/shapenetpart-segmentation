"""Segment one text point cloud or a prepared batch without supplying pose."""

import argparse
from pathlib import Path

import numpy as np
import torch

from data import NAMES, normalize
from metrics import VALID_PARTS
from .evaluate import configure
from .system import System


def read(path, category, seed):
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as f:
            x, c = f["x"], f["categories"]
        if x.ndim != 3 or x.shape[1:] not in ((3, 1024), (6, 1024)) or not len(x):
            raise ValueError("Expected normalized x [B,3 or 6,1024]")
        if c.dtype.kind not in "iu" or c.shape != (len(x),):
            raise ValueError("Expected one integer category per object")
        return x, c, {}
    if category is None:
        raise ValueError("Specify --category for text input")
    a = np.loadtxt(path, dtype=np.float32, ndmin=2)
    if not len(a) or a.shape[1] not in (3, 6, 7) or not np.isfinite(a[:, :6]).all():
        raise ValueError(
            "Expected XYZ or XYZ + normals, optionally followed by a part label"
        )
    a = a[:, :6].copy()
    a[:, :3] = normalize(a[:, :3])
    if a.shape[1] == 6:
        a[:, 3:] /= np.maximum(np.linalg.norm(a[:, 3:], axis=1, keepdims=True), 1e-8)
    idx = np.random.default_rng(seed).choice(len(a), 1024, replace=len(a) < 1024)
    return a[idx].T[None], np.array([NAMES.index(category)]), dict(row_index=idx[None])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--category", choices=NAMES)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--weights",
        type=Path,
        help="Override both new weights with a local training directory",
    )
    args = p.parse_args()
    if args.batch < 1 or args.out.exists():
        p.error("Provide a new output path and a positive batch size")
    configure(args.device)
    x, c, extra = read(args.source, args.category, args.seed)
    x = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)
    c = torch.as_tensor(c, dtype=torch.long)
    model = System(args.weights).to(args.device)
    preds = [
        model(a.to(args.device), b.to(args.device)).cpu().byte().numpy()
        for a, b in zip(x.split(args.batch), c.split(args.batch))
    ]
    labels = np.concatenate(preds)
    assert VALID_PARTS[c.numpy()[:, None], labels].all()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.savez_compressed(f, predictions=labels, categories=c.numpy(), **extra)
    print(args.out, labels.shape)


if __name__ == "__main__":
    main()
