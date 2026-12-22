"""Figures. Every text can be replaced through the `text` argument, e.g. for a translation."""

import matplotlib.pyplot as plt

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
SKELETON = [
    ("l_shoulder", "r_shoulder"), ("l_hip", "r_hip"), ("nose", "l_shoulder"), ("nose", "r_shoulder"),
    *[(f"{s}_{a}", f"{s}_{b}") for s in "lr" for a, b in (
        ("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"),
        ("knee", "ankle"), ("ankle", "heel"), ("heel", "foot_index"), ("ankle", "foot_index"))]]
TEXT = {
    "time": "time [s]", "angle": "right knee angle [°]", "every_frame": "every frame (25 fps)",
    "sampled": "4 samples per second", "bottom": "repetition {n}: {v:.0f}°", "jump": "jump {n}",
    "x": "x [m]", "y": "y [m] (away from the camera)", "z": "z [m]",
    "track": "Right wrist track", "angle_title": "Right knee angle", "front": "Front view",
    "side": "Side view", "origin": "origin", "repetition": "repetition",
    "min_angle": "smallest knee angle [°]", "right": "Right knee", "left": "Left knee",
}


def _axes(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)


def plot_coordinate_system(positions, time, text=None):
    """Skeleton at one moment, seen from the front (x, z) and from the side (y, z)."""
    text = TEXT | (text or {})
    points = positions[positions.time == time].set_index("object")
    fig, axes = plt.subplots(1, 2, figsize=(9, 5), sharey=True)
    for ax, axis, title in zip(axes, "xy", (text["front"], text["side"])):
        for a, b in SKELETON:
            pair = points.reindex([f"p1_{a}", f"p1_{b}"])  # a missing landmark leaves a gap
            ax.plot(pair[axis], pair.z, color=MUTED, linewidth=2, marker="o", markersize=4)
        ax.axhline(0, color=GRID, linewidth=2)
        for end, name in (((0.45, 0), axis), ((0, 0.45), "z")):
            ax.annotate("", end, (0, 0), arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 2})
            ax.text(end[0] + 0.03, end[1] + 0.03, name, color=INK, fontsize=12, weight="bold")
        ax.plot(0, 0, "o", color=BLUE, markersize=8)
        ax.text(-0.03, -0.09, text["origin"], color=INK, ha="center")
        _axes(ax, text[axis], text["z"] if axis == "x" else "", title)
        ax.set_aspect("equal")
        ax.set_xlim(-0.7, 0.7)
        ax.set_ylim(-0.15, None)
    fig.tight_layout()
    return fig


def plot_technique(angle, angle_all, repetitions, jumps, wrist, text=None):
    """Knee angle over time with repetitions and jumps, and the wrist track."""
    text = TEXT | (text or {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8), width_ratios=[3.4, 1])
    ax1.plot(angle_all.index, angle_all, color=BLUE, linewidth=2, label=text["every_frame"])
    ax1.plot(angle.index, angle, "o", color=ORANGE, markersize=4, label=text["sampled"])
    for n, rep in repetitions.iterrows():
        ax1.text((rep.start + rep.end) / 2, rep.min_all_frames - 5,
                 text["bottom"].format(n=n, v=rep.min_all_frames), ha="center", va="top",
                 color=INK, fontsize=9)
    for n, t in enumerate(sorted(jumps.index), 1):
        ax1.annotate(text["jump"].format(n=n), (t, angle[t]), (t + 0.5, angle[t] - 28), color=INK,
                     fontsize=9, arrowprops={"arrowstyle": "->", "color": INK})
    ax1.set_ylim(25, 190)
    ax1.legend(loc="upper right", ncols=2, frameon=False, labelcolor=INK)
    _axes(ax1, text["time"], text["angle"], text["angle_title"])
    ax2.plot(wrist.x, wrist.z, color=BLUE, linewidth=1.5, marker="o", markersize=3)
    ax2.set_aspect("equal", adjustable="datalim")
    _axes(ax2, text["x"], text["z"], text["track"])
    fig.tight_layout()
    return fig


def plot_model_spread(minima, text=None):
    """Smallest angle per repetition; `minima` has columns side, model, repetition, angle."""
    text = TEXT | (text or {})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, side in zip(axes, ("right", "left")):
        for model, color, marker in (("full", BLUE, "o"), ("heavy", ORANGE, "s")):
            rows = minima[(minima.side == side) & (minima.model == model)]
            ax.plot(rows.repetition, rows.angle, color=color, marker=marker, linewidth=2,
                    markersize=8, label=model)
        _axes(ax, text["repetition"], text["min_angle"] if side == "right" else "", text[side])
        ax.set_xticks(range(1, int(minima.repetition.max()) + 1))
        ax.set_ylim(25, 65)
    axes[0].legend(frameon=False, loc="upper left", ncols=2, labelcolor=INK)
    fig.tight_layout()
    return fig
