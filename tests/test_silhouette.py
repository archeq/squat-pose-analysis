import cv2
import numpy as np
import pandas as pd
import pytest

from squat_pose.silhouette import lowest_edge, track_lowest_edge


def picture():
    """Bright floor, dark shorts ending in row 60, a dark shoe below them and a bright leg to the right."""
    gray = np.full((120, 100), 90, np.uint8)
    gray[20:60, 20:60] = 15
    gray[90:100, 30:70] = 15
    return gray


def test_edge_is_the_first_bright_row_below_the_hip():
    assert lowest_edge(picture(), hip=(45, 40), left=20, right=10) == 60


def test_a_shoe_below_the_shorts_is_ignored():
    gray = picture()
    gray[90:100, :] = 15
    assert lowest_edge(gray, hip=(45, 40), left=20, right=10) == 60


def test_lowest_column_wins():
    gray = picture()
    gray[60:70, 30:40] = 15
    assert lowest_edge(gray, hip=(45, 40), left=20, right=10) == 70


def test_a_single_dark_column_is_treated_as_noise():
    gray = picture()
    gray[60:80, 35] = 15
    assert lowest_edge(gray, hip=(45, 40), left=20, right=10) == 60


def test_no_edge_gives_nan():
    assert np.isnan(lowest_edge(np.full((50, 50), 15, np.uint8), hip=(25, 25), left=10, right=10))


@pytest.mark.parametrize("hip", [(5, 40), (95, 40)])
def test_columns_outside_the_picture_are_skipped(hip):
    gray = np.full((120, 100), 90, np.uint8)
    gray[20:60, :] = 15
    assert lowest_edge(gray, hip=hip, left=20, right=20) == 60


@pytest.mark.parametrize("hip", [(45, 500), (45, -30), (-80, 40), (300, 40)])
def test_a_hip_outside_the_picture_gives_nan(hip):
    assert np.isnan(lowest_edge(picture(), hip=hip, left=20, right=100))


@pytest.fixture
def video(tmp_path):
    """Three frames in which the shorts end in rows 60, 70 and 65."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (100, 120))
    for end in (60, 70, 65):
        gray = np.full((120, 100), 90, np.uint8)
        gray[20:end, 10:80] = 15
        writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    writer.release()
    return path


def hips(count):
    return pd.DataFrame({"u": 45, "v": 40}, index=[k / 10 for k in range(count)])


def test_edge_is_tracked_through_a_video(video):
    edge = track_lowest_edge(video, hips(3))
    assert edge.index.tolist() == [0.0, 0.1, 0.2]
    assert edge.tolist() == pytest.approx([60, 70, 65], abs=1)


def test_frames_without_a_person_are_skipped(video):
    edge = track_lowest_edge(video, hips(3).drop(0.1))
    assert edge.index.tolist() == [0.0, 0.2]
    assert edge.tolist() == pytest.approx([60, 65], abs=1)


def test_landmarks_may_end_before_the_video(video):
    assert track_lowest_edge(video, hips(2)).tolist() == pytest.approx([60, 70], abs=1)


def test_a_video_shorter_than_the_landmarks_is_an_error(video):
    with pytest.raises(ValueError, match="shorter than the landmarks"):
        track_lowest_edge(video, hips(4))
