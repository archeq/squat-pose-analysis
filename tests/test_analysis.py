import numpy as np
import pandas as pd
import pytest

from squat_pose.analysis import (
    compare_repetitions,
    find_repetitions,
    image_angle,
    joint_angle,
    sampling_loss,
    segment_length,
    squat_depth,
)


def positions(**points):
    return pd.DataFrame([{"object": f"p1_{name}", "x": p[0], "y": p[1], "z": p[2], "time": t}
                         for name, series in points.items() for t, p in series.items()])


def test_right_angle_and_straight_leg():
    pos = positions(r_hip={0: (0, 1, 1), 1: (0, 0, 2)}, r_knee={0: (0, 0, 1), 1: (0, 0, 1)},
                    r_ankle={0: (0, 0, 0), 1: (0, 0, 0)})
    assert joint_angle(pos, "r_hip", "r_knee", "r_ankle").tolist() == pytest.approx([90, 180])


def test_angle_skips_moments_with_a_missing_point():
    pos = positions(r_hip={0: (0, 1, 1)}, r_knee={0: (0, 0, 1), 1: (0, 0, 1)},
                    r_ankle={0: (0, 0, 0), 1: (0, 0, 0)})
    assert joint_angle(pos, "r_hip", "r_knee", "r_ankle").index.tolist() == [0]


def pixels(**points):
    return pd.DataFrame([{"person": 1, "point": name, "u": u, "v": v, "time": t}
                         for name, series in points.items() for t, (u, v) in series.items()])


def test_image_angle_uses_pixel_positions():
    det = pixels(r_hip={0: (100, 300), 1: (300, 100)}, r_knee={0: (300, 300), 1: (300, 300)},
                 r_ankle={0: (300, 500), 1: (300, 500)})
    assert image_angle(det, "r_hip", "r_knee", "r_ankle").tolist() == pytest.approx([90, 180])


def test_image_angle_skips_moments_with_a_missing_point():
    det = pixels(r_hip={0: (100, 300)}, r_knee={0: (300, 300), 1: (300, 300)},
                 r_ankle={0: (300, 500), 1: (300, 500)})
    assert image_angle(det, "r_hip", "r_knee", "r_ankle").index.tolist() == [0]


def test_segment_length():
    pos = positions(r_knee={0: (0, 0, 0.5)}, r_ankle={0: (0.3, 0.4, 0.5)})
    assert segment_length(pos, "r_knee", "r_ankle").loc[0] == pytest.approx(0.5)


def squat_signal(step):
    t = np.arange(0, 12, step)
    return pd.Series(115 + 55 * np.cos(2 * np.pi * t / 4), index=t)


def test_each_dip_below_the_threshold_is_one_repetition():
    reps = find_repetitions(squat_signal(0.04), threshold=120)
    assert len(reps) == 3
    assert [round(s) for s, _ in reps] == [1, 5, 9]


def test_short_glitches_are_not_repetitions():
    angle = squat_signal(0.04)
    angle.iloc[2] = 40
    assert len(find_repetitions(angle, threshold=120)) == 3


def test_comparison_uses_the_same_windows_for_both_rates():
    full, sampled = squat_signal(0.04), squat_signal(0.25)
    table = compare_repetitions(sampled, full, find_repetitions(full))
    assert table["min_all_frames"].tolist() == pytest.approx([60, 60, 60], abs=0.2)
    assert (table["min_sampled"] >= table["min_all_frames"] - 1e-9).all()
    assert table.index.tolist() == [1, 2, 3]


def test_no_repetitions_give_an_empty_table_with_columns():
    table = compare_repetitions(squat_signal(0.25), squat_signal(0.04), [])
    assert table.empty and table.min_all_frames.tolist() == []


def test_repetition_without_landmarks_has_no_minimum():
    full = squat_signal(0.04)
    windows = find_repetitions(full)
    start, end = windows[1]
    table = compare_repetitions(full, full.drop(full.loc[start:end].index), windows)
    assert table.min_all_frames.isna().tolist() == [False, True, False]


def test_detection_gap_does_not_merge_repetitions():
    angle = squat_signal(0.04)
    assert len(find_repetitions(angle.drop(angle.loc[2.5:4.5].index))) == 3


def test_sampling_loss_covers_the_worst_start_of_the_sampling_grid():
    t = np.arange(0, 4, 0.05)
    angle = pd.Series(np.where(np.abs(t - 2) < 0.7, 40 + 100 * np.abs(t - 2), 160), index=t)
    windows = find_repetitions(angle)
    on_grid = compare_repetitions(angle.iloc[::5], angle, windows).difference.tolist()
    assert on_grid == pytest.approx([0])  # 2.0 s happens to be a sample
    assert sampling_loss(angle, windows, step=0.25).tolist() == pytest.approx([10])  # 0.1 s away


def test_sampling_loss_is_zero_when_the_bottom_is_held():
    t = np.arange(0, 4, 0.05)
    angle = pd.Series(np.where(np.abs(t - 2) < 0.5, 40, 160), index=t)
    assert sampling_loss(angle, find_repetitions(angle), step=0.25).tolist() == [0]


def test_squat_depth_is_measured_from_the_ankle_in_centimetres():
    # shin: 200 px = 0.4 m, so one pixel is 0.2 cm; ankle in row 500
    times = [0.0, 1.0, 2.0, 3.0]
    det = pixels(r_hip={0.0: (300, 100), 1.0: (200, 400), 2.0: (300, 100), 3.0: (200, 400)},
                 r_knee=dict.fromkeys(times, (300, 300)), r_ankle=dict.fromkeys(times, (300, 500)))
    pos = positions(r_knee=dict.fromkeys(times, (0, 0, 0.5)), r_ankle=dict.fromkeys(times, (0, 0, 0.1)))
    edge = pd.Series([200, 450, 200, 430], index=times)
    depth = squat_depth(edge, det, pos, [(0.5, 1.5), (2.5, 3.0)])
    assert depth.edge_px.tolist() == [450, 430]
    assert depth.above_ankle_cm.tolist() == pytest.approx([10, 14])
    assert depth.index.tolist() == [1, 2]
