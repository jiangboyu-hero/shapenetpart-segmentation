import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from checkpoint import load_predictor
from data import ShapeNetPart, NAMES, PARTS
from metrics import shape_iou
from train import run_epoch


COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]


def plot_example(xyz, target, prediction, category, out, title, standalone=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    name = NAMES[category]
    parts = PARTS[name]
    fig = plt.figure(figsize=(10, 4.7))
    html = make_subplots(rows=1, cols=3, specs=[[{"type": "scatter3d"}] * 3],
                         subplot_titles=["部件真值", "模型预测", "错误位置"])
    # ShapeNetPart uses Y as its upright axis. Display it vertically in both renderers.
    for j, (labels, caption) in enumerate([(target, "Ground truth"), (prediction, "Prediction")]):
        ax = fig.add_subplot(1, 2, j + 1, projection="3d")
        for part, color in zip(parts, COLORS):
            pts = xyz[labels == part]
            if not len(pts):
                continue
            ax.scatter(pts[:, 0], pts[:, 2], pts[:, 1], s=4, color=color, label=str(part))
            html.add_trace(go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers",
                marker=dict(size=2.3, color=color), name=f"部件 {part}", legendgroup=str(part),
                showlegend=(j == 0 or not np.any(target == part)),
                hovertemplate=f"部件 {part}<extra></extra>"), 1, j + 1)
        ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1), title=caption)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        ax.legend(title="Part ID", loc="lower left", fontsize=8)
    matches = prediction == target
    for selected, label, color in [(matches, "正确", "#c8d1da"), (~matches, "错分", "#c43523")]:
        points = xyz[selected]
        html.add_trace(go.Scatter3d(
            x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers", name=label,
            marker=dict(size=2.5 if label == "错分" else 1.8, color=color),
            customdata=np.column_stack((target[selected], prediction[selected])),
            hovertemplate="真值 %{customdata[0]} → 预测 %{customdata[1]}<extra></extra>"), 1, 3)

    fig.suptitle(f"{name}  |  shape IoU {shape_iou(prediction, target, category):.2%}")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    axis = dict(range=[-1, 1], visible=False)
    scene = dict(aspectmode="cube", camera=dict(up=dict(x=0, y=1, z=0),
                 eye=dict(x=1.25, y=0.7, z=1.4)), xaxis=axis, yaxis=axis, zaxis=axis)
    html.update_scenes(**scene)
    html.update_layout(title=dict(text=title, x=0.02), template="plotly_white",
                       legend=dict(orientation="h", y=-0.02), margin=dict(l=5, r=5, t=105, b=40))
    sync_cameras = """
    const graph = document.getElementById('{plot_id}');
    const cameras = ['scene.camera', 'scene2.camera', 'scene3.camera'];
    let syncing = false;
    graph.on('plotly_relayout', function(update) {
        const changed = cameras.find(key => update[key]);
        if (!changed || syncing) return;
        syncing = true;
        const edits = {};
        for (const key of cameras) {
            if (key !== changed) edits[key] = update[changed];
        }
        Plotly.relayout(graph, edits).finally(() => { syncing = false; });
    });
    """
    html.write_html(out / f"{name}.html", include_plotlyjs=True if standalone else "directory",
                    post_script=sync_cameras, config={"displaylogo": False, "responsive": True})
    np.savez_compressed(out / f"{name}.npz", xyz=xyz, target=target,
                        prediction=prediction, category=category)


@torch.inference_mode()
def predict_example(model, x, category, device):
    inputs = torch.from_numpy(x[None]).to(device)
    classes = torch.tensor([category], device=device)
    return model(inputs, classes).argmax(1)[0].cpu().numpy()


def visualize(model, ds, device, out):
    seen = set()
    for index, (_, category) in enumerate(ds.items):
        if category in seen:
            continue
        seen.add(category)
        x, category, y = ds[index]
        prediction = predict_example(model, x, category, device)
        plot_example(x[:3].T, y, prediction, category, out,
                     f"ShapeNetPart · {NAMES[category]} · {ds.split} · {len(y)} 点")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ensemble-with", nargs="+", default=[], metavar="CHECKPOINT",
                        help="Average these models' point probabilities with the first model")
    parser.add_argument("--data")
    parser.add_argument("--out")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--points", type=int)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--eval-seed", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if (args.points is not None or args.eval_seed is not None or args.ensemble_with) and not args.out:
        parser.error("--out is required for a changed sampling protocol or an ensemble")

    torch.set_num_threads(4)
    model, cfg, members = load_predictor([args.checkpoint, *args.ensemble_with], args.device)
    points = cfg["points"] if args.points is None else args.points
    eval_seed = cfg.get("eval_seed", cfg["seed"]) if args.eval_seed is None else args.eval_seed
    batch = cfg["batch_size"] if args.batch_size is None else args.batch_size
    if batch < 1:
        parser.error("--batch-size must be positive")
    ds = ShapeNetPart(args.data or cfg["data"], args.split, points, cfg["normals"], eval_seed,
                      cache=False)
    result = run_epoch(model, DataLoader(ds, batch_size=batch), args.device)
    result.update(split=args.split, points=points, eval_seed=eval_seed)
    if len(members) > 1:
        result["ensemble"] = {"method": "equal_mean_point_probabilities", "members": members}
    else:
        result.update(checkpoint=args.checkpoint, selected_epoch=members[0]["selected_epoch"])
    ck_dir = Path(args.checkpoint).parent
    if ck_dir.resolve().is_relative_to(Path(__file__).resolve().parent / "experiments"):
        ck_dir = Path("runs") / ck_dir.name
    out = Path(args.out) if args.out else ck_dir / args.split
    out.mkdir(parents=True, exist_ok=True)
    report = json.dumps(result, indent=2)
    (out / "metrics.json").write_text(report, encoding="utf-8")
    print(report, flush=True)
    if args.visualize:
        visualize(model, ds, args.device, out)


if __name__ == "__main__":
    main()
