"""Part 3: joint angles, repetitions and consistency checks."""

import numpy as np
import pandas as pd


def point(positions, name, person=1):
    rows = positions[positions.object == f"p{person}_{name}"]
    return rows.set_index("time")[["x", "y", "z"]]


def joint_angle(positions, a, vertex, c, person=1):
    """Angle in degrees at `vertex` for every moment in which all three points are present."""
    pa, pv, pc = (point(positions, name, person) for name in (a, vertex, c))
    times = pa.index.intersection(pv.index).intersection(pc.index)
    v1 = (pa.loc[times] - pv.loc[times]).to_numpy()
    v2 = (pc.loc[times] - pv.loc[times]).to_numpy()
    cos = (v1 * v2).sum(axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    return pd.Series(np.degrees(np.arccos(np.clip(cos, -1, 1))), index=times, name=vertex)


def segment_length(positions, a, b, person=1):
    d = (point(positions, a, person) - point(positions, b, person)).dropna()
    return np.sqrt((d ** 2).sum(axis=1))


def find_repetitions(angle, threshold=120, min_duration=0.5):
    """(start, end) of every continuous stretch below `threshold` lasting at least `min_duration`."""
    below = (angle < threshold).to_numpy()
    edges = np.flatnonzero(np.diff(np.r_[0, below.astype(int), 0]))
    windows = [(float(angle.index[s]), float(angle.index[e - 1]))
               for s, e in zip(edges[::2], edges[1::2])]
    return [(s, e) for s, e in windows if e - s >= min_duration]


def compare_repetitions(sampled, all_frames, repetitions):
    """Smallest angle in each repetition, from 4 samples per second and from every frame."""
    rows = []
    for start, end in repetitions:
        s, f = sampled.loc[start:end], all_frames.loc[start:end]
        rows.append({"start": start, "end": end, "min_sampled": s.min(), "min_all_frames": f.min(),
                     "difference": s.min() - f.min(), "time_of_min": f.idxmin()})
    return pd.DataFrame(rows, index=pd.RangeIndex(1, len(rows) + 1, name="repetition"))


def largest_jumps(angle, count=2):
    """Moments with the largest change since the previous sample."""
    change = angle.diff().dropna()
    return change.loc[change.abs().nlargest(count).index]
