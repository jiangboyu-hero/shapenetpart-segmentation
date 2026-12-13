"""Render the paired comparison for the course report, using only the CSV."""
import json
from matplotlib import font_manager, pyplot as plt
import numpy as np
from .compare import HERE, ARCHIVE, paired_interval


def main():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    choices = ["Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "Arial Unicode MS"]
    plt.rcParams.update({"font.family": ["DejaVu Sans"] + [f for f in choices if f in fonts],
                         "text.color": "#162c40", "font.size": 12})
    a = np.genfromtxt(ARCHIVE, names=True, delimiter=",")
    c = a["category"].astype(int)
    d = (a["dod_iou"]-a["ooo_iou"])*100
    counts = np.bincount(c)
    avg = np.bincount(c, weights=d)/counts
    bounds = paired_interval(d/100, c)
    names = [m["name"] for m in json.loads((HERE/"model.json").read_text())["categories"]]
    fig = plt.figure(figsize=(13.6, 7.65), facecolor="white")
    green, ink, gray = "#007969", "#163d65", "#51677b"
    fig.text(.05, .914, "相同的 1024 个点，DOD 在 16 类中的 15 类取得更高 IoU", fontsize=23)
    fig.text(.05, .852, "ShapeNetPart   /   2,874 件测试物体   /   DOD 相对组员原三模型 OOO 的变化，单位为百分点", color=gray)
    fig.add_artist(plt.Line2D([.05, .95], [.812, .812], color="#cdd9e2"))
    fig.text(.05, .742, "两种平均方式均有提升", fontsize=17)
    for y, label, score, (lo, hi) in zip([.639, .524], ["Instance mIoU", "Class mIoU"],
                                         [d.mean(), avg.mean()], bounds):
        fig.text(.05, y, label, fontsize=14)
        fig.text(.221, y, f"{score:+.3f}", color=green, weight="bold", fontsize=17)
        fig.text(.316, y, f"[{lo:.3f}, {hi:.3f}]", fontsize=12, color=gray)
    fig.text(.05, .451, "括号内为按类别分层的配对 95% 置信区间。", color=gray, fontsize=11)
    total = int((a["dod_correct"]-a["ooo_correct"]).sum())
    edge = int((a["dod_boundary_correct"]-a["ooo_boundary_correct"]).sum())
    frac = edge/total
    fig.text(.05, .339, f"净减少的 {total:,} 个错点中，{frac:.1%} 来自边界", fontsize=15)
    ax = fig.add_axes([.05, .219, .392, .072])
    ax.barh(0, frac, color=ink)
    ax.barh(0, 1-frac, left=frac, color="#c4d9ea")
    ax.set_xlim(0, 1)
    ax.axis("off")
    fig.text(.05, .165, f"边界点   {edge:,}", color=ink)
    fig.text(.442, .165, f"内部点   {total-edge:,}", color=gray, ha="right")
    fig.text(.05, .069, "边界由真值标签和 8 近邻定义，仅用于事后分析。", color=gray, fontsize=11)
    fig.text(.514, .742, "各类别平均 IoU 变化", fontsize=17)
    fig.text(.946, .742, "括号内为物体数", color=gray, ha="right", fontsize=11)
    ax = fig.add_axes([.641, .138, .307, .565])
    ax.axvline(0, color="#91a8b6", lw=1)
    for j, k in enumerate(np.argsort(avg)):
        v = avg[k]
        color = green if v >= 0 else "#ae4716"
        ax.barh(j, v, height=.56, color=color)
        ax.text(-.29, j, f"{names[k]} ({counts[k]})", va="center", ha="right", fontsize=10.5)
        ax.text(max(0, v)+.11, j, f"{v:+.3f}", color=color, va="center", fontsize=10.5)
    ax.set(xlim=(-.2, 8.38), ylim=(-.6, 15.6))
    ax.axis("off")
    fig.text(.514, .069, "Bag 只有 14 件，增幅最大。Skateboard 略有下降。", color=gray, fontsize=11)
    fig.savefig(HERE / "results/comparison.png", dpi=180)


if __name__ == "__main__":
    main()
