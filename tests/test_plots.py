import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from squat_pose.analysis import compare_repetitions, find_repetitions
from squat_pose.plots import plot_coordinate_system, plot_model_spread, plot_technique


def test_coordinate_system_is_drawn_when_a_knee_is_missing():
    points = ["nose"] + [f"{s}_{p}" for s in "lr" for p in (
        "shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "foot_index")]
    positions = pd.DataFrame({"object": [f"p1_{p}" for p in points if p != "l_knee"],
                              "x": 0.0, "y": 0.0, "z": 1.0, "time": 0.0})
    assert plot_coordinate_system(positions, 0.0)


def test_model_spread_shows_every_angle_in_a_panel_per_source():
    minima = pd.DataFrame([{"source": s, "model": m, "repetition": n, "angle": a}
                           for s, m, n, a in (("positions", "full", 1, 20), ("positions", "heavy", 1, 80),
                                              ("image", "full", 1, 42), ("image", "heavy", 1, 43))])
    axes = plot_model_spread(minima).axes
    assert [ax.get_title(loc="left") for ax in axes] == ["From 3D positions", "From the image"]
    for ax, angles in zip(axes, ([20, 80], [42, 43])):
        assert [line.get_ydata()[0] for line in ax.lines] == angles
        assert ax.get_ylim()[0] < 20 and ax.get_ylim()[1] > 80


@pytest.mark.parametrize("jump_time", [1.5, 2.5])  # a fast descent and a fast ascent
def test_jump_and_repetition_labels_do_not_overlap(jump_time):
    t = np.arange(0, 14.75, 0.25)
    angle = pd.Series(np.where(np.abs(t - 2) < 0.6, 40 + 34 * np.abs(t - 2), 160), index=t)
    wrist = pd.DataFrame({"x": [0.0, 0.1], "z": [1.0, 1.2]})
    repetitions = compare_repetitions(angle, angle, find_repetitions(angle))
    fig = plot_technique(angle, angle, repetitions, angle.diff().loc[[jump_time]], wrist)
    fig.canvas.draw()
    repetition, jump = (label.get_window_extent() for label in fig.axes[0].texts)
    assert not repetition.overlaps(jump)
    assert "°)" in fig.axes[0].texts[1].get_text()


def test_coordinate_system_colors_left_and_right_sides():
    points = ["nose"] + [f"{s}_{p}" for s in "lr" for p in (
        "shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "foot_index")]
    positions = pd.DataFrame({"object": [f"p1_{p}" for p in points],
                              "x": 0.0, "y": 0.0, "z": 1.0, "time": 0.0})
    fig = plot_coordinate_system(positions, 0.0)
    colors = {line.get_color() for line in fig.axes[0].lines}
    assert "#257de0" in colors and "#f47230" in colors


def test_model_spread_shades_gap_between_models():
    minima = pd.DataFrame([{"source": s, "model": m, "repetition": n, "angle": a}
                           for s in ("positions", "image")
                           for n, (f, h) in ((1, (60, 42)), (2, (58, 44)))
                           for m, a in (("full", f), ("heavy", h))])
    fig = plot_model_spread(minima)
    assert all(len(ax.collections) == 1 for ax in fig.axes)
    assert all(len(ax.texts) == 4 for ax in fig.axes)
