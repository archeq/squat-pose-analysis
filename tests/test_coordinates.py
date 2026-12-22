import numpy as np
import pandas as pd
import pytest

from squat_pose.coordinates import check_sampling, to_team_frame


def row(time, point, x, y, z, visibility=0.9):
    return {"time": time, "object": f"p1_{point}", "person": 1, "point": point,
            "x": x, "y": y, "z": z, "u": 0, "v": 0, "visibility": visibility}


def test_height_is_measured_from_the_lowest_foot_point():
    det = pd.DataFrame([row(3.25, "r_knee", 0.081, 0.398, -0.034),
                        row(3.25, "r_heel", 0.0, 0.880, 0.0),
                        row(3.25, "l_foot_index", 0.0, 0.910, 0.0)])
    knee = to_team_frame(det).set_index("object").loc["p1_r_knee"]
    assert (knee.x, knee.y, knee.z) == pytest.approx((0.081, -0.034, 0.512))


def test_poorly_visible_points_are_dropped():
    det = pd.DataFrame([row(0, "r_heel", 0, 0.9, 0), row(0, "r_knee", 0, 0.4, 0, visibility=0.49)])
    assert to_team_frame(det, min_visibility=0.5).object.tolist() == ["p1_r_heel"]


def test_moments_without_visible_feet_are_dropped():
    det = pd.DataFrame([row(0, "r_heel", 0, 0.9, 0), row(0.25, "r_knee", 0, 0.4, 0)])
    assert to_team_frame(det).time.tolist() == [0]


def test_sampling_check_reports_gaps():
    result = check_sampling(np.array([0, 0.25, 0.5, 1.25]), step=0.25)
    assert result == {"moments": 4, "gaps": [(0.5, 1.25)]}
