"""Part 3: joint angles, repetitions and consistency checks."""

import numpy as np
import pandas as pd


def point(positions, name, person=1):
    rows = positions[positions.object == f"p{person}_{name}"]
    return rows.set_index("time")[["x", "y", "z"]]


def image_point(detections, name, person=1):
    rows = detections[(detections.point == name) & (detections.person == person)]
    return rows.set_index("time")[["u", "v"]]


def _angle(pa, pv, pc, name):
    """Angle in degrees at `pv` for every moment in which all three points are present."""
    times = pa.index.intersection(pv.index).intersection(pc.index)
    v1 = (pa.loc[times] - pv.loc[times]).to_numpy()
    v2 = (pc.loc[times] - pv.loc[times]).to_numpy()
    cos = (v1 * v2).sum(axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    return pd.Series(np.degrees(np.arccos(np.clip(cos, -1, 1))), index=times, name=name)


def joint_angle(positions, a, vertex, c, person=1):
    """Angle at `vertex` in metres, so it includes the depth estimated by the model."""
    return _angle(*(point(positions, name, person) for name in (a, vertex, c)), vertex)


def image_angle(detections, a, vertex, c, person=1):
    """Angle at `vertex` in the image plane, without depth. Meant for a camera placed to the side."""
    return _angle(*(image_point(detections, name, person) for name in (a, vertex, c)), vertex)


def segment_length(positions, a, b, person=1):
    d = (point(positions, a, person) - point(positions, b, person)).dropna()
    return np.sqrt((d ** 2).sum(axis=1))


def find_repetitions(angle, threshold=120, min_duration=0.5, max_gap=0.5):
    """(start, end) of every continuous stretch below `threshold` lasting at least `min_duration`.

    A pause in the data longer than `max_gap` seconds ends the stretch.
    """
    times = angle.index.to_numpy(dtype=float)
    parts = np.split(np.arange(len(times)), np.flatnonzero(np.diff(times) > max_gap) + 1)
    windows = []
    for part in parts:
        below = (angle.iloc[part] < threshold).to_numpy()
        edges = np.flatnonzero(np.diff(np.r_[0, below.astype(int), 0]))
        windows += [(float(times[part[s]]), float(times[part[e - 1]]))
                    for s, e in zip(edges[::2], edges[1::2])]
    return [(s, e) for s, e in windows if e - s >= min_duration]


def compare_repetitions(sampled, all_frames, repetitions):
    """Smallest angle in each repetition, from 4 samples per second and from every frame.

    A repetition without data gets NaN.
    """
    columns = ["start", "end", "min_sampled", "min_all_frames", "difference", "time_of_min"]
    rows = []
    for start, end in repetitions:
        s, f = sampled.loc[start:end], all_frames.loc[start:end]
        rows.append({"start": start, "end": end, "min_sampled": s.min(), "min_all_frames": f.min(),
                     "difference": s.min() - f.min(), "time_of_min": np.nan if f.empty else f.idxmin()})
    return pd.DataFrame(rows, columns=columns, index=pd.RangeIndex(1, len(rows) + 1, name="repetition"))


def sampling_loss(angle_all, repetitions, step=0.25):
    """Largest error of the smallest angle in each repetition over all starts of the sampling grid."""
    times = angle_all.index.to_numpy(dtype=float)
    losses = []
    for start in times[times < times[0] + step - 1e-9]:
        nearest = angle_all.index.get_indexer(np.arange(start, times[-1], step), method="nearest")
        losses.append(compare_repetitions(angle_all.iloc[nearest], angle_all, repetitions).difference)
    return pd.concat(losses, axis=1).max(axis=1)


def squat_depth(edge, detections, positions, repetitions):
    """Lowest shorts edge in each repetition: image row, and height above the right ankle in cm.

    The scale comes from the right shin: its length in metres and, while standing, in pixels.
    """
    knee, ankle = image_point(detections, "r_knee"), image_point(detections, "r_ankle")
    standing = image_angle(detections, "r_hip", "r_knee", "r_ankle") > 160
    shin_px = np.hypot(*(knee - ankle)[standing].to_numpy().T)
    cm_per_px = 100 * segment_length(positions, "r_knee", "r_ankle").median() / np.median(shin_px)
    rows = [{"edge_px": edge.loc[s:e].max(),
             "above_ankle_cm": (ankle.v.loc[s:e].median() - edge.loc[s:e].max()) * cm_per_px}
            for s, e in repetitions]
    return pd.DataFrame(rows, index=pd.RangeIndex(1, len(rows) + 1, name="repetition"))


def largest_jumps(angle, count=2):
    """Moments with the largest change since the previous sample."""
    change = angle.diff().dropna()
    return change.loc[change.abs().nlargest(count).index]
