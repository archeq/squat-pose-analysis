# Squat pose analysis

Can a pretrained pose model tell a coach which squat was deepest? This project finds 33 body landmarks in a short
squat recording with [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker),
converts them to metres in a floor-based coordinate system, and measures how far the knee angle can be trusted.

A university project for a *sports data analysis* course. The full analysis is in
[notebooks/squat_analysis.ipynb](notebooks/squat_analysis.ipynb).

![Right knee angle over time and the wrist track](figures/technique.png)

## Results

* All five repetitions are clearly visible. In each one the right knee bends to about 45–48° (`full` model).
* The right knee differs between repetitions by 2.3°. Switching from the `full` to the `heavy` model changes it by
  7.5–11.4°, so the model error is larger than the differences a coach would want to compare.
* The right shin appears 15% shorter at the bottom than in standing. The camera stands in front of the athlete, so the
  model has to guess how far the knee moves towards it.
* Four samples per second miss the smallest right knee angle by at most 0.6°, thanks to the pause at the bottom.

A camera placed to the side would be the first thing to improve.

![Smallest knee angle by model and leg](figures/model_spread.png)

## Layout

```
src/squat_pose/     pose detection, coordinates, analysis, figures
scripts/            pipeline, notebook builder, local submission builder, anonymity check
notebooks/          notebook source (percent format) and the executed notebook
results/            landmarks, positions.csv and result tables
figures/            figures written by the notebook
docs/design.md      coordinate system and design decisions
tests/              unit tests
```

`results/positions.csv` has the columns `object,x,y,z,time`, for example `p1_r_knee`: person 1, right knee.

## Running

Needs [uv](https://docs.astral.sh/uv/) and `ffmpeg`.

```bash
uv sync
uv run pytest
uv run python scripts/build_notebook.py                # rebuild the notebook from the stored landmarks
uv run python scripts/run_pipeline.py --video my_squat.mp4 --start 11 --end 49   # analyse another recording
```

The text in the notebook describes the recording below, so update it after analysing another one.

## Footage

The analysed clip is 0:11–0:49 of [this YouTube video](https://www.youtube.com/watch?v=YI-CU9_GUd4), under the standard
YouTube licence. The footage and the annotated video are not part of this repository.
`src/squat_pose/pose.py` is based on starter code provided with the course assignment.
