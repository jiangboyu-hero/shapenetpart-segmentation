"""Compare OOO and DOD on paired objects. The archived CSV only needs NumPy."""
import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results/objects.csv"


def measurements(x, y, category, ooo, dod):
    import torch
    from metrics import _shape_scores, VALID_PARTS

    if y.shape != (len(category), 1024) or x.shape != (len(category), 6, 1024):
        raise ValueError("Expected paired 1024-point objects")
    for labels in (y, ooo, dod):
        if (labels.shape != y.shape or labels.min() < 0 or labels.max() >= 50
                or not VALID_PARTS[category[:, None], labels].all()):
            raise ValueError("Invalid part labels")

    # The regions depend only on ground truth and XYZ. Exclude the query itself.
    xyz = torch.from_numpy(x[:, :3]).transpose(1, 2).contiguous()
    dist = torch.cdist(xyz, xyz)
    dist.diagonal(dim1=1, dim2=2).fill_(float("inf"))
    idx = dist.topk(8, largest=False, sorted=True).indices.numpy()
    rows = np.arange(len(y))
    edge = (y[rows[:, None, None], idx] != y[:, :, None]).any(2)
    counts = np.stack([np.bincount(t, minlength=50) for t in y])
    small = counts[rows[:, None], y] * 20 <= y.shape[1]
    data = dict(category=category, boundary=edge.sum(1), small=small.sum(1))
    for key, pred in (("ooo", ooo), ("dod", dod)):
        correct = pred == y
        data[key + "_iou"] = _shape_scores(pred, y, category)[0]
        data[key + "_correct"] = correct.sum(1)
        data[key + "_boundary_correct"] = (edge & correct).sum(1)
        data[key + "_small_correct"] = (small & correct).sum(1)
    return [dict(zip(data, row)) for row in zip(*data.values())]


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(root, device):
    import torch
    from checkpoint import load_predictor
    from data import ShapeNetPart
    from .inference import Predictor

    torch.set_num_threads(3)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    ds = ShapeNetPart(root, "test", 1024, True, 42, cache=False)
    if len(ds) != 2874:
        raise ValueError("Expected the complete test split")
    paths = [HERE.parent / "experiments" / ("local_geometry_normals" + suffix) / "best.pt"
             for suffix in ("", "_seed7", "_seed2026")]
    original = load_predictor(paths, device)[0]
    stable = Predictor().to(device)
    rows = []
    with torch.inference_mode():
        for x, c, y in torch.utils.data.DataLoader(ds, batch_size=12):
            a, b = x.to(device), c.to(device)
            ooo = original(a, b).argmax(1).cpu().numpy()
            dod = stable(a, b).cpu().numpy()
            rows.extend(measurements(x.numpy(), y.numpy(), c.numpy(), ooo, dod))
            if len(rows) % 240 == 0:
                print(f"{len(rows)}/{len(ds)}", flush=True)
    return rows


def paired_interval(delta, categories, reps=5000):
    rng = np.random.default_rng(42)
    means = []
    sizes = []
    for k in range(16):
        group = delta[categories == k]
        n = len(group)
        sizes.append(n)
        means.append(np.concatenate([
            group[rng.integers(n, size=(min(128, reps-i), n))].mean(1)
            for i in range(0, reps, 128)]))
    draws = np.stack(means)
    return np.percentile([np.average(draws, axis=0, weights=sizes), draws.mean(0)],
                         [2.5, 97.5], axis=1).T * 100


def report(path):
    a = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf8")
    c = a["category"]
    if len(c) != 2874 or not np.array_equal(np.unique(c), np.arange(16)):
        raise ValueError("Missing objects or categories")
    scores = np.stack([a["ooo_iou"], a["dod_iou"]])
    grouped = np.stack([scores[:, c == k].mean(1) for k in range(16)], axis=1)
    print("                         OOO       DOD    delta (pp)")
    def show(name, v):
        left, right = v * 100
        print(f"{name:18s} {left:9.3f} {right:9.3f} {right-left:+9.3f}")
    show("Instance mIoU", scores.mean(1))
    show("Class mIoU", grouped.mean(1))
    for part in ("", "boundary_", "small_"):
        total = len(c)*1024 if not part else int(a[part[:-1]].sum())
        correct = np.array([a[key + part + "correct"].sum() for key in ("ooo_", "dod_")])
        show(part + "accuracy", correct / total)
        print(f"  errors / {total}: {total-correct[0]} -> {total-correct[1]}")
    delta = scores[1] - scores[0]
    print("win/tie/loss:", (delta > 0).sum(), (delta == 0).sum(), (delta < 0).sum())
    print("95% paired CI (Instance, Class) in pp:", paired_interval(delta, c).round(3))
    import json
    for k, item in enumerate(json.loads((HERE / "model.json").read_text())["categories"]):
        show(f"{item['name']} ({(c == k).sum()})", grouped[:, k])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, help="Re-run both ensembles on the raw dataset")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--out", type=Path, help="New CSV for a full evaluation")
    args = p.parse_args()
    if args.data is None and args.out is not None:
        p.error("--out requires --data")
    if args.data is not None:
        if not args.out or args.out.exists():
            p.error("Provide a new CSV path with --out")
        write_csv(args.out, evaluate(args.data, args.device))
    report(args.out or ARCHIVE)
