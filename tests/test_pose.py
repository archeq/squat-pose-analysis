import cv2
import numpy as np
import pytest

from squat_pose.pose import POINTS, is_sample, open_video, side


def test_landmark_names_match_mediapipe_order():
    assert len(POINTS) == len(set(POINTS)) == 33
    assert (POINTS[0], POINTS[11], POINTS[24], POINTS[26], POINTS[28], POINTS[32]) == (
        "nose", "l_shoulder", "r_hip", "r_knee", "r_ankle", "r_foot_index")


def test_side_of_points():
    assert [side(i) for i in (0, 11, 12)] == ["centre", "left", "right"]


def test_four_samples_per_second_at_25_fps():
    taken, count = [], 0
    for frame in range(50):
        if is_sample(frame, count, fps=25, step=0.25):
            taken.append(frame)
            count += 1
    assert len(taken) == 8
    assert np.abs(np.array(taken) / 25 - np.arange(8) * 0.25).max() <= 0.021


def test_missing_video_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        open_video(tmp_path / "none.mp4")


def test_unreadable_video_is_reported(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        open_video(bad)
    assert cv2.__version__
