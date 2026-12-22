import matplotlib
import pandas as pd

matplotlib.use("Agg")

from squat_pose.plots import plot_coordinate_system


def test_coordinate_system_is_drawn_when_a_knee_is_missing():
    points = ["nose"] + [f"{s}_{p}" for s in "lr" for p in (
        "shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "foot_index")]
    positions = pd.DataFrame({"object": [f"p1_{p}" for p in points if p != "l_knee"],
                              "x": 0.0, "y": 0.0, "z": 1.0, "time": 0.0})
    assert plot_coordinate_system(positions, 0.0)
