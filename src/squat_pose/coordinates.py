"""Part 2: convert MediaPipe world landmarks to our coordinate system."""

from itertools import pairwise

import numpy as np
import pandas as pd

FEET = ["l_heel", "r_heel", "l_foot_index", "r_foot_index"]


def to_team_frame(detections, min_visibility=0.5):
    """Origin on the floor below the hip centre; x right, y away from the camera, z up (metres).

    The floor is the lowest visible foot landmark at a given moment, so moments with no visible
    foot landmark are dropped.
    """
    det = detections[detections.visibility >= min_visibility]
    feet = det[det.point.isin(FEET)]
    floor = feet.groupby(["time", "person"]).y.max().rename("y_floor")
    det = det.join(floor, on=["time", "person"])
    return (pd.DataFrame({"object": det.object, "x": det.x, "y": det.z, "z": det.y_floor - det.y,
                          "time": det.time})
            .dropna().round(3).reset_index(drop=True))


def check_sampling(times, step=0.25):
    """Number of sampled moments and every gap longer than one step."""
    times = np.unique(times)
    gaps = [(float(a), float(b)) for a, b in pairwise(times) if b - a > step * 1.01]
    return {"moments": len(times), "gaps": gaps}
