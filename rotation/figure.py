"""Plot class IoU from the anonymous archive. Requires Matplotlib."""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from .report import METHODS, read


def plot(path):
    u, _, c = read()
    names = "Airplane Bag Cap Car Chair Earphone Guitar Knife Lamp Laptop Motorbike Mug Pistol Rocket Skateboard Table".split()
    means = np.stack([100 * u[:, :, c == i].mean(-1) for i in range(16)], axis=-1)
    auto = METHODS.index("automatic")
    clean = means[0, auto]
    rotated = means[1:4].mean(0)
    old, new = rotated[METHODS.index("DOD")], rotated[auto]
    ink, grey, red, teal = "#142d43", "#4c6378", "#c45636", "#00766d"
    fig = plt.figure(figsize=(14, 8), facecolor="white")

    def label(x, y, s, size, color=ink, **kwargs):
        fig.text(x, y, s, color=color, fontsize=size, **kwargs)

    label(
        0.06,
        0.927,
        "Rotation robustness across 16 object categories",
        24,
        weight="bold",
    )
    label(
        0.06,
        0.875,
        "ShapeNetPart    /    2,874 objects    /    1,024 points    /    mean of three independent SO(3) draws per object",
        13,
        grey,
    )
    ax = fig.add_axes([0.16, 0.104, 0.54, 0.65])
    for i, idx in enumerate(np.argsort(-new)):
        a, b, h = old[idx], new[idx], clean[idx]
        ax.plot([a, b], [i, i], color="#ccd6de", lw=2, zorder=1)
        ax.scatter([a, b], [i, i], s=67, color=[red, teal], zorder=3)
        ax.scatter(h, i, s=160, color=ink, marker="|", linewidths=2, zorder=4)
        ax.text(a - 1.4, i, f"{a:.1f}", ha="right", va="center", color=red, fontsize=10)
        ax.text(
            max(b, h) + 1.5,
            i,
            f"{b:.1f}",
            ha="left",
            va="center",
            color=teal,
            fontsize=10,
            weight="bold",
        )
    ax.set(
        xlim=(10, 105),
        ylim=(15.7, -0.8),
        yticks=range(16),
        yticklabels=np.array(names)[np.argsort(-new)],
        xticks=range(20, 101, 20),
    )
    ax.tick_params(colors=grey, length=0, labelsize=11)
    ax.grid(axis="x", color="#eef2f5")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.set_xlabel(
        "Mean object IoU within category (%)", color=grey, fontsize=11, labelpad=8
    )
    for x, col, desc in [
        (0.065, red, "DOD  /  rotated XYZ"),
        (0.282, teal, "Automatic  /  rotated XYZ"),
        (0.54, ink, "Automatic  /  clean + normals"),
    ]:
        label(x, 0.807, ("●  " if col != ink else "|  ") + desc, 12, col, weight="bold")
    for y, s, value, col in [
        (0.67, "DOD   ·   rotated", old.mean(), red),
        (0.47, "Automatic   ·   rotated", new.mean(), teal),
        (0.27, "Automatic   ·   clean", clean.mean(), ink),
    ]:
        label(0.743, y, s, 13, col, weight="bold")
        label(0.743, y - 0.079, f"{value:.3f}%", 29, col, weight="bold")
        label(0.743, y - 0.12, "Class mIoU", 12, grey)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    plot(p.parse_args().out)
