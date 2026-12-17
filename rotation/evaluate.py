"""Replay the five frozen conditions on the course test split."""

import argparse
from pathlib import Path
import torch
import numpy as np
from data import ShapeNetPart
from metrics import VALID_PARTS, _shape_scores
from .network import random_rotation
from .report import CASES, METHODS, summarize
from .system import System


def configure(device):
    torch.set_num_threads(3)
    if device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
            raise RuntimeError("Use CPU or an sm_89 or newer CUDA device")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def inputs(x, case):
    """Rotate coordinates and optionally normals. Discard the rotation before prediction."""
    if case == "clean":
        return x
    if case not in CASES:
        raise ValueError(case)
    with_normals = case == "so3_normals"
    seed = 42 if with_normals else int(case.split("_")[1])
    R = random_rotation(len(x), seed, x.device)
    xyz = R @ x[:, :3]
    return torch.cat([xyz, R @ x[:, 3:]], 1) if with_normals else xyz


def scores(pred, truth, c):
    if set(pred) != set(METHODS):
        raise ValueError("Incomplete ablations")
    rows = []
    for k in METHODS:
        p = pred[k]
        if (
            p.shape != truth.shape
            or p.min() < 0
            or p.max() >= 50
            or not VALID_PARTS[c[:, None], p].all()
        ):
            raise ValueError(k)
        rows.append((_shape_scores(p, truth, c)[0], (p == truth).sum(1)))
    return tuple(np.stack(v) for v in zip(*rows))


def save_results(path, results, c, gates):
    iou, correct = (np.stack(v) for v in zip(*results))
    with path.open("xb") as f:
        np.savez_compressed(
            f,
            cases=CASES,
            methods=METHODS,
            categories=c,
            gate=gates,
            iou=iou,
            correct=correct.astype(np.uint16),
        )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--batch", type=int)
    p.add_argument(
        "--weights",
        type=Path,
        help="Override both new weights with a local training directory",
    )
    args = p.parse_args()
    batch = (
        args.batch if args.batch is not None else (12 if args.device == "cuda" else 2)
    )
    if args.out.exists() or batch < 1:
        p.error("Provide a new output filename and a positive batch size")
    configure(args.device)
    data = ShapeNetPart(args.data, "test", 1024, True, 42, cache=False)
    if len(data) != 2874:
        raise ValueError("Expected 2874 test objects")
    x, c, y = map(np.stack, zip(*data))
    model = System(args.weights).to(args.device)
    x = torch.as_tensor(x, device=args.device)
    cls = torch.as_tensor(c, device=args.device)
    results = []
    gates = np.empty((len(CASES), len(c)), dtype=np.float32)
    for row, case in enumerate(CASES):
        cloud = inputs(x, case)
        pred = {k: np.empty(y.shape, dtype=np.uint8) for k in METHODS}
        for i in range(0, len(c), batch):
            ix = slice(i, i + batch)
            out, g = model(cloud[ix], cls[ix], ablate=True)
            gates[row, ix] = g.cpu().numpy()
            for k in METHODS:
                pred[k][ix] = out[k].byte().cpu().numpy()
            if i % (batch * 25) == 0:
                print(case, i, len(c), flush=True)
        results.append(scores(pred, y, c))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    save_results(args.out, results, c, gates)
    summarize(args.out)


if __name__ == "__main__":
    main()
