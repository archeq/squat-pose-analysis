"""Part 1: run MediaPipe Pose Landmarker on a clip and draw the skeleton with a legend.

Based on the starter code provided with the course assignment.
"""

import csv
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp

vision = mp.tasks.vision

POINTS = [
    "nose", "l_eye_inner", "l_eye", "l_eye_outer", "r_eye_inner", "r_eye", "r_eye_outer",
    "l_ear", "r_ear", "l_mouth", "r_mouth", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
    "l_wrist", "r_wrist", "l_pinky", "r_pinky", "l_index", "r_index", "l_thumb", "r_thumb",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_heel", "r_heel",
    "l_foot_index", "r_foot_index",
]
COLORS = {"left": (0, 165, 255), "right": (255, 160, 0), "centre": (235, 235, 235)}  # BGR
CONNECTIONS = [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS]
COLUMNS = ["time", "object", "person", "point", "x", "y", "z", "u", "v", "visibility"]
MODEL_URL = ("https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-{title}"
             "/resolve/main/pose_landmarker_{variant}.task")


@dataclass(frozen=True)
class Legend:
    """Legend texts; ASCII only, because cv2.putText cannot draw other characters."""

    sport: str = "barbell squat"
    people: str = "people"
    left: str = "left side of the body"
    right: str = "right side of the body"


def side(i):
    return {"l_": "left", "r_": "right"}.get(POINTS[i][:2], "centre")


def is_sample(frame, samples_taken, fps, step):
    """Does this frame open the next sampling interval?"""
    return frame >= round(samples_taken * step * fps)


def open_video(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"No recording at {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot read {path} as a video")
    return cap


def video_info(path):
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"width": size[0], "height": size[1], "fps": fps, "frames": frames,
            "duration_s": round(frames / fps, 2)}


def ensure_model(variant, folder):
    path = Path(folder) / f"pose_landmarker_{variant}.task"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL.format(title=variant.title(), variant=variant), partial)
        partial.replace(path)
    return path


def draw_legend(img, legend, people, t):
    s = img.shape[1] / 1280
    rows = [(f"{legend.sport} | t = {t:6.2f} s", None), (f"{legend.people}: {people}", None),
            (legend.left, COLORS["left"]), (legend.right, COLORS["right"])]
    dy = int(26 * s)
    background = img.copy()
    cv2.rectangle(background, (8, 8), (int(340 * s), 16 + dy * len(rows)), (0, 0, 0), -1)
    cv2.addWeighted(background, 0.55, img, 0.45, 0, img)
    for i, (text, color) in enumerate(rows):
        x, y = int(18 * s), 8 + dy * (i + 1)
        if color:
            cv2.rectangle(img, (x, y - int(14 * s)), (x + int(14 * s), y), color, -1)
            x += int(22 * s)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s,
                    (255, 255, 255), max(1, round(1.5 * s)), cv2.LINE_AA)


def draw_skeleton(img, uv, label):
    s = img.shape[1] / 1280
    for a, b in CONNECTIONS:
        color = COLORS[side(a) if side(a) == side(b) else "centre"]
        cv2.line(img, uv[a], uv[b], color, max(2, round(2 * s)), cv2.LINE_AA)
    for i, p in enumerate(uv):
        cv2.circle(img, p, max(3, round(4 * s)), COLORS[side(i)], -1, cv2.LINE_AA)
    cv2.putText(img, label, (uv[0][0] + 14, uv[0][1] - 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.6 * s, (255, 255, 255), max(1, round(1.5 * s)), cv2.LINE_AA)


def run_pose(video, model_path, out_dir, legend=None, people=1, step=0.25, max_s=120, prefix="p"):
    """Detect landmarks in every frame.

    Writes to `out_dir`: annotated.mp4 (H.264), detections.csv (one sample per `step` seconds)
    and detections_all.csv (every frame). Returns a summary with the processing time.
    """
    legend = legend or Legend()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = video_info(video)
    fps, w, h = info["fps"], info["width"], info["height"]
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO, num_poses=people)
    raw_video = out_dir / "annotated_raw.mp4"
    cap = open_video(video)
    writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    frame_no = samples = with_person = 0
    inference_s = 0.0
    with (vision.PoseLandmarker.create_from_options(options) as detector,
          open(out_dir / "detections.csv", "w", newline="", encoding="utf-8") as f_sampled,
          open(out_dir / "detections_all.csv", "w", newline="", encoding="utf-8") as f_all):
        sampled, every = csv.writer(f_sampled), csv.writer(f_all)
        sampled.writerow(COLUMNS)
        every.writerow(COLUMNS)
        while True:
            ok, frame = cap.read()
            if not ok or frame_no / fps > max_s:
                break
            take = is_sample(frame_no, samples, fps, step)
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            start = time.perf_counter()
            result = detector.detect_for_video(image, int(frame_no * 1000 / fps))
            inference_s += time.perf_counter() - start
            with_person += bool(result.pose_landmarks)
            poses = zip(result.pose_landmarks, result.pose_world_landmarks)
            for person, (image_points, world_points) in enumerate(poses, 1):
                uv = [(int(p.x * w), int(p.y * h)) for p in image_points]
                draw_skeleton(frame, uv, f"{prefix}{person}")
                for i, (p, q) in enumerate(zip(image_points, world_points)):
                    values = [f"p{person}_{POINTS[i]}", person, POINTS[i], round(q.x, 3),
                              round(q.y, 3), round(q.z, 3), *uv[i], round(p.visibility or 0, 2)]
                    every.writerow([f"{frame_no / fps:.2f}", *values])
                    if take:
                        sampled.writerow([f"{samples * step:.2f}", *values])
            samples += take
            draw_legend(frame, legend, len(result.pose_landmarks), frame_no / fps)
            writer.write(frame)
            frame_no += 1
    cap.release()
    writer.release()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw_video), "-c:v", "libx264",
                    "-preset", "veryfast", "-pix_fmt", "yuv420p", str(out_dir / "annotated.mp4")],
                   check=True)
    raw_video.unlink()
    return {"frames": frame_no, "frames_with_person": with_person, "samples": samples,
            "ms_per_frame": round(1000 * inference_s / max(frame_no, 1), 1)}


def save_frames(video, frame_numbers, folder, name="assessment"):
    """Save chosen frames as <name>_1.jpg, <name>_2.jpg, ..."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cap = open_video(video)
    paths = []
    for k, number in enumerate(frame_numbers, 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(number))
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Cannot read frame {number} of {video}")
        paths.append(folder / f"{name}_{k}.jpg")
        cv2.imwrite(str(paths[-1]), frame)
    cap.release()
    return paths
