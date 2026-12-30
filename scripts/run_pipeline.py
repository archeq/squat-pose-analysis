"""Run both pose models on a recording and store the landmarks in results/<name>/.

The recording and the annotated videos stay in git-ignored folders.

Usage:
    uv run python scripts/run_pipeline.py empty_bar --video source.mp4 --start 5 --end 19.7
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from squat_pose.analysis import image_point
from squat_pose.pose import ensure_model, run_pose, video_info
from squat_pose.silhouette import track_lowest_edge

MODELS = ("full", "heavy")
CHOSEN = "heavy"  # source of the positions; see section 2 of the notebooks


def measure_depth(clip, results):
    """Lowest edge of the shorts in every frame, as a depth measure that does not use the knee angle."""
    every = pd.read_csv(results / f"detections_all_{CHOSEN}.csv.gz")
    edge = track_lowest_edge(clip, image_point(every, "r_hip"))
    edge.round().astype("Int64").to_csv(results / "shorts_edge.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="name of the recording, e.g. empty_bar or loaded")
    parser.add_argument("--video", type=Path, help="source recording; omit to reuse data/raw/<name>.mp4")
    parser.add_argument("--start", type=float, default=0, help="seconds")
    parser.add_argument("--end", type=float, help="seconds")
    args = parser.parse_args()
    clip = ROOT / "data" / "raw" / f"{args.name}.mp4"
    output = ROOT / "output" / args.name
    if args.video:
        clip.parent.mkdir(parents=True, exist_ok=True)
        end = ["-to", str(args.end)] if args.end else []
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(args.start), *end, "-i",
                        str(args.video), "-an", "-map_metadata", "-1", "-c:v", "libx264", "-crf", "16",
                        "-preset", "veryfast", "-pix_fmt", "yuv420p", str(clip)], check=True)
    results = ROOT / "results" / args.name
    results.mkdir(parents=True, exist_ok=True)
    summary = {"clip": video_info(clip), "test_15_s": {}}
    for model in MODELS:
        path = ensure_model(model, ROOT / "data" / "raw" / "models")
        summary["test_15_s"][model] = run_pose(clip, path, output / f"test_{model}", max_s=15)
        run_pose(clip, path, output / model)
        every = pd.read_csv(output / model / "detections_all.csv")
        every.to_csv(results / f"detections_all_{model}.csv.gz", index=False,
                     compression={"method": "gzip", "mtime": 0})
        print(model, summary["test_15_s"][model])
    sampled = pd.read_csv(output / CHOSEN / "detections.csv")
    sampled.to_csv(results / "detections.csv", index=False)
    measure_depth(clip, results)
    (results / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
