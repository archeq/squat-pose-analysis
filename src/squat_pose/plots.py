"""Figures. Every text can be replaced through the `text` argument, e.g. for a translation."""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
TIME_CMAP = LinearSegmentedColormap.from_list("time_grad", [BLUE, "#7c5ce0", ORANGE])
SKELETON = [
    ("l_shoulder", "r_shoulder"), ("l_hip", "r_hip"), ("nose", "l_shoulder"), ("nose", "r_shoulder"),
    *[(f"{s}_{a}", f"{s}_{b}") for s in "lr" for a, b in (
        ("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"),
        ("knee", "ankle"), ("ankle", "heel"), ("heel", "foot_index"), ("ankle", "foot_index"))]]
TEXT = {
    "time": "time [s]", "angle": "right knee angle [°]", "every_frame": "every frame (30 fps)",
    "sampled": "4 samples per second", "threshold": "120° threshold", "bottom": "repetition {n}: {v:.0f}°",
    "jump": "jump {n}", "x": "x [m]", "y": "y [m] (away from the camera)", "z": "z [m]",
    "track": "Right wrist track", "angle_title": "Right knee angle", "camera": "Camera view",
    "across": "View along the x axis", "origin": "origin", "repetition": "repetition",
    "min_angle": "smallest knee angle [°]", "positions": "From 3D positions",
    "image": "From the image", "right_side": "right side", "left_side": "left side",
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


def _segment_color(a, b):
    if a.startswith("r_") and b.startswith("r_"):
        return BLUE
    if a.startswith("l_") and b.startswith("l_"):
        return ORANGE
    return MUTED


def plot_coordinate_system(positions, time, text=None):
    """Skeleton at one moment, seen by the camera (x, z) and along the x axis (y, z)."""
    text = TEXT | (text or {})
    points = positions[positions.time == time].set_index("object")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 5.2), sharey=True)
    halo = {"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.85}
    for ax, axis, title in zip(axes, "xy", (text["camera"], text["across"])):
        for a, b in SKELETON:
            pair = points.reindex([f"p1_{a}", f"p1_{b}"])  # a missing landmark leaves a gap
            ax.plot(pair[axis], pair.z, color=_segment_color(a, b), linewidth=2.1,
                    marker="o", markersize=4, zorder=2)
        ax.axhline(0, color=GRID, linewidth=2, zorder=1)
        ax.annotate("", (0.45, 0), (0, 0), arrowprops={"arrowstyle": "->", "color": INK, "lw": 2}, zorder=3)
        ax.annotate("", (0, 0.45), (0, 0), arrowprops={"arrowstyle": "->", "color": INK, "lw": 2}, zorder=3)
        ax.text(0.47, 0.03, axis, color=INK, fontsize=12, weight="bold", bbox=halo, zorder=4)
        ax.text(-0.06, 0.44, "z", color=INK, fontsize=12, weight="bold", ha="right", va="center",
                bbox=halo, zorder=4)
        ax.plot(0, 0, "o", color=INK, markersize=7, zorder=4)
        ax.text(-0.03, -0.09, text["origin"], color=INK, ha="center", bbox=halo, zorder=4)
        _axes(ax, text[axis], text["z"] if axis == "x" else "", title)
        ax.set_aspect("equal")
        ax.set_xlim(-0.7, 0.7)
        ax.set_ylim(-0.15, None)
    handles = [
        Line2D([0], [0], color=BLUE, lw=2.2, marker="o", ms=4, label=text["right_side"]),
        Line2D([0], [0], color=ORANGE, lw=2.2, marker="o", ms=4, label=text["left_side"]),
    ]
    axes[0].legend(handles=handles, loc="upper left", frameon=False, labelcolor=INK)
    fig.tight_layout()
    return fig


def plot_technique(angle, angle_all, repetitions, jumps, track, text=None):
    """Knee angle over time with repetitions and jumps, and the track (x, z) of one landmark."""
    text = TEXT | (text or {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.9), width_ratios=[3.2, 1.15])
    ax1.axhline(120, color=MUTED, linestyle="--", linewidth=1.0, alpha=0.65, label=text["threshold"])
    ax1.plot(angle_all.index, angle_all, color=BLUE, linewidth=2, label=text["every_frame"])
    ax1.plot(angle.index, angle, "o", color=ORANGE, markersize=4, label=text["sampled"])
    for n, rep in repetitions.iterrows():
        ax1.text((rep.start + rep.end) / 2, rep.min_all_frames - 5,
                 text["bottom"].format(n=n, v=rep.min_all_frames), ha="center", va="top",
                 color=INK, fontsize=9)
    for n, t in enumerate(sorted(jumps.index), 1):
        outside = -1 if jumps[t] < 0 else 1  # left of a descent, right of an ascent
        delta = f"{jumps[t]:+.0f}°".replace("-", "−")
        ax1.annotate(f"{text['jump'].format(n=n)}\n({delta})", (t, angle[t]), (22 * outside, 12),
                     color=INK, fontsize=8.5, ha="right" if outside < 0 else "left", va="bottom",
                     textcoords="offset points", arrowprops={"arrowstyle": "->", "color": INK})
    ax1.set_ylim(25, 192)
    ax1.legend(loc="upper right", ncols=3, frameon=False, labelcolor=INK, fontsize=9)
    _axes(ax1, text["time"], text["angle"], text["angle_title"])

    ax2.plot(track.x, track.z, color="#b8c4d4", linewidth=1.1, zorder=1)
    scatter = ax2.scatter(track.x, track.z, c=track.index, cmap=TIME_CMAP, s=22, zorder=2, edgecolors="none")
    if len(track) > 0:
        ax2.scatter([track.x.iloc[0]], [track.z.iloc[0]], facecolor="white", edgecolor=BLUE,
                    s=55, linewidth=1.8, zorder=3)
    ax2.set_aspect("equal", adjustable="datalim")
    _axes(ax2, text["x"], text["z"], text["track"])
    cbar = fig.colorbar(scatter, ax=ax2, pad=0.05, fraction=0.055)
    cbar.set_label(text["time"], color=MUTED, fontsize=9)
    cbar.ax.tick_params(colors=MUTED, labelsize=8)
    cbar.outline.set_edgecolor(GRID)
    fig.tight_layout()
    return fig


def plot_model_spread(minima, text=None):
    """Smallest angle per repetition; `minima` has columns source, model, repetition, angle.

    `source` is "positions" (3D) or "image" (2D).
    """
    text = TEXT | (text or {})
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=True)
    y_min, y_max = minima.angle.min() - 7, minima.angle.max() + 11
    for ax, source in zip(axes, ("positions", "image")):
        series = {}
        for model, color, marker in (("full", BLUE, "o"), ("heavy", ORANGE, "s")):
            rows = minima[(minima.source == source) & (minima.model == model)].sort_values("repetition")
            ax.plot(rows.repetition, rows.angle, color=color, marker=marker, linewidth=2,
                    markersize=7.5, label=model, zorder=3)
            series[model] = rows.set_index("repetition").angle
        common = series["full"].index.intersection(series["heavy"].index)
        if len(common) >= 2:
            ax.fill_between(common, series["full"].loc[common], series["heavy"].loc[common],
                            color=MUTED, alpha=0.12, zorder=1)
        for rep in common:
            f_val, h_val = series["full"].loc[rep], series["heavy"].loc[rep]
            f_up = f_val >= h_val
            for val, color, up in ((f_val, BLUE, f_up), (h_val, ORANGE, not f_up)):
                ax.annotate(f"{val:.0f}°", (rep, val), (0, 8 if up else -13),
                            textcoords="offset points", ha="center", va="bottom" if up else "top",
                            fontsize=8, color=color, weight="bold")
        _axes(ax, text["repetition"], text["min_angle"] if source == "positions" else "", text[source])
        ax.set_xticks(range(1, int(minima.repetition.max()) + 1))
        ax.set_ylim(y_min, y_max)
    axes[0].legend(frameon=False, loc="upper left", ncols=2, labelcolor=INK)
    fig.tight_layout()
    return fig
