"""Run both pose models on a recording and store the landmarks in results/.

The recording and the annotated videos stay in git-ignored folders.

Usage:
    uv run python scripts/run_pipeline.py --video source.mp4 --start 5 --end 19.7
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from squat_pose.pose import ensure_model, run_pose, video_info

CLIP = ROOT / "data" / "raw" / "clip.mp4"
MODELS = ("full", "heavy")
CHOSEN = "heavy"  # source of the positions; see section 2 of the notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, help="source recording; omit to reuse data/raw/clip.mp4")
    parser.add_argument("--start", type=float, default=0, help="seconds")
    parser.add_argument("--end", type=float, help="seconds")
    args = parser.parse_args()
    if args.video:
        CLIP.parent.mkdir(parents=True, exist_ok=True)
        end = ["-to", str(args.end)] if args.end else []
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(args.start), *end, "-i",
                        str(args.video), "-an", "-map_metadata", "-1", "-c:v", "libx264", "-crf", "16",
                        "-preset", "veryfast", "-pix_fmt", "yuv420p", str(CLIP)], check=True)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    summary = {"clip": video_info(CLIP), "test_15_s": {}}
    for model in MODELS:
        path = ensure_model(model, ROOT / "data" / "raw" / "models")
        summary["test_15_s"][model] = run_pose(CLIP, path, ROOT / "output" / f"test_{model}", max_s=15)
        run_pose(CLIP, path, ROOT / "output" / model)
        every = pd.read_csv(ROOT / "output" / model / "detections_all.csv")
        every.to_csv(results / f"detections_all_{model}.csv.gz", index=False,
                     compression={"method": "gzip", "mtime": 0})
        print(model, summary["test_15_s"][model])
    sampled = pd.read_csv(ROOT / "output" / CHOSEN / "detections.csv")
    sampled.to_csv(results / "detections.csv", index=False)
    (results / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
