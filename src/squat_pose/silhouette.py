"""Squat depth without the pose model: the lowest edge of the dark shorts against the brighter floor."""

import cv2
import numpy as np
import pandas as pd


def lowest_edge(gray, hip, left=160, right=60, threshold=40):
    """Row of the lowest shorts edge near `hip` (u, v), or NaN when no edge is found.

    In every column we go down from the hip to the first bright pixel, so shoes further down do not count.
    """
    u, v = int(hip[0]), int(hip[1])
    height, width = gray.shape
    if not (0 <= u < width and 0 <= v < height):
        return np.nan
    bright = gray[v:, max(0, u - left):u + right] >= threshold
    rows = np.where(bright.any(axis=0), bright.argmax(axis=0), np.nan)
    rows = pd.Series(rows).rolling(5, center=True, min_periods=1).median()  # drops single noisy columns
    return v + rows.max()


def track_lowest_edge(video, hip, threshold=40):
    """Lowest shorts edge [px] at every moment in `hip`, which holds u, v by time in seconds."""
    cap = cv2.VideoCapture(str(video))
    numbers = np.round(hip.index.to_numpy(dtype=float) * cap.get(cv2.CAP_PROP_FPS)).astype(int)
    points = dict(zip(numbers.tolist(), hip.to_numpy()))
    edges = []
    for number in range(numbers.max() + 1):
        if not cap.grab():
            break
        if number in points:
            gray = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2GRAY)
            edges.append(lowest_edge(cv2.GaussianBlur(gray, (5, 5), 0), points[number], threshold=threshold))
    cap.release()
    if len(edges) < len(hip):
        raise ValueError("the video is shorter than the landmarks")
    return pd.Series(edges, index=hip.index, name="edge_px")
