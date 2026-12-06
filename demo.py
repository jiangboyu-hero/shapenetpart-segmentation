"""Run a single-object demonstration with the published segmentation weights."""
import argparse
from pathlib import Path

import numpy as np
import torch

from checkpoint import load_predictor
from data import NAMES, ShapeNetPart, normalize
from evaluate import plot_example, predict_example
from metrics import shape_iou


EXPERIMENTS = Path(__file__).resolve().parent / "experiments"
DEFAULT_CHECKPOINT = EXPERIMENTS / "local_geometry_2048_finetune/best.pt"


def chair_surface(count, seed):
    """Sample an original chair made of boxes, weighted by box-face area."""
    # Coordinates are (front, up, right). Each box has an analytic normal and part ID.
    boxes = [
        ((-0.39, 0.42, 0), (0.10, 0.81, 0.83), 12),   # back
        ((0.02, -0.015, 0), (0.92, 0.115, 0.85), 13),  # seat
    ]
    for x in (-0.33, 0.35):
        for z in (-0.33, 0.33):
            boxes.append(((x, -0.385, z), (0.095, 0.63, 0.095), 14))
    centers, sizes, parts = (np.asarray(values) for values in zip(*boxes))
    face_areas = sizes.prod(axis=1, keepdims=True) / sizes
    # Both signs of every face have the same area.
    areas = np.repeat(face_areas[:, :, None], 2, axis=2).ravel()
    rng = np.random.default_rng(seed)
    faces = rng.choice(len(areas), count, p=areas / areas.sum())
    box, axis, side = np.unravel_index(faces, (len(boxes), 3, 2))
    sign = 2 * side - 1
    positions = rng.uniform(-0.5, 0.5, size=(count, 3))
    positions[np.arange(count), axis] = sign * 0.5
    xyz = normalize((centers[box] + sizes[box] * positions).astype(np.float32))
    normals = np.zeros((count, 3), dtype=np.float32)
    normals[np.arange(count), axis] = sign
    return np.column_stack((xyz, normals)).T.copy(), NAMES.index("Chair"), parts[box]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    weights.add_argument("--ensemble", action="store_true", help="Use the three published 1024-point models")
    parser.add_argument("--data", help="Unpacked ShapeNetPart root to use a real test shape")
    parser.add_argument("--category", choices=NAMES, default="Chair")
    parser.add_argument("--out", type=Path, default=Path("runs/demo"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if not args.data and args.category != "Chair":
        parser.error("Supply --data for a ShapeNetPart example of this category")
    torch.set_num_threads(4)
    paths = [args.checkpoint]
    if args.ensemble:
        paths = [EXPERIMENTS / f"local_geometry_normals{suffix}/best.pt"
                 for suffix in ("", "_seed7", "_seed2026")]
    model, cfg, _ = load_predictor(paths, args.device)
    seed = cfg.get("eval_seed", cfg["seed"])
    if args.data:
        ds = ShapeNetPart(args.data, "test", cfg["points"], cfg["normals"], seed, cache=False)
        index = next(i for i, (_, c) in enumerate(ds.items) if NAMES[c] == args.category)
        x, category, target = ds[index]
        origin = f"ShapeNetPart 测试样本 · {args.category} · {ds.items[index][0].stem}"
    else:
        x, category, target = chair_surface(cfg["points"], seed)
        if not cfg["normals"]:
            x = x[:3]
        origin = "程序生成的椅子 · 现场推理示例"
    prediction = predict_example(model, x, category, args.device)
    score = shape_iou(prediction, target, category)
    method = "三模型概率平均" if args.ensemble else "单模型"
    title = f"{origin}<br><sup>{method} · {len(target)} 点 · 单物体 IoU {score:.2%} · 红色为错分点</sup>"
    plot_example(x[:3].T, target, prediction, category, args.out, title, standalone=True)
    print(f"{args.category}: {len(target)} points, shape IoU {score:.4f}")
    print((args.out / f"{args.category}.html").resolve())


if __name__ == "__main__":
    main()
