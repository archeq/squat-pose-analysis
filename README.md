# Squat pose analysis

Can a pretrained pose model tell a coach which squat was deepest? This project finds 33 body landmarks in a short
squat recording with [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker),
converts them to metres in a floor-based coordinate system, and measures how far the knee angle can be trusted.

A university project for a *sports data analysis* course. The full analysis is in
[notebooks/squat_analysis.ipynb](notebooks/squat_analysis.ipynb).

![Right knee angle over time and the wrist track](figures/technique.png)

## Results

* The camera stands to the right of the athlete, so the knee moves across the image. The length of the
  right shin stays consistent (standard deviation 0.011 m) and it does not get shorter at the bottom.
* In 3D the right knee bends to 38–39° in all four repetitions (`heavy` model). They differ by 1.0°, but switching to the
  `full` model changes the angle by 7.4–13.0°, so 3D angles cannot rank the repetitions.
* Measured directly in the image, the two models agree to within 2.4°. This is the better way to use a side view.
* Four samples per second can miss up to 9.0° of the bend in a fast repetition, and up to 2.2° with a pause at the bottom.
* The bar was empty, to keep plates out of the view. Balance is different under load, so the angles describe an unloaded
  squat only.
* The left side is hidden behind the body. The model guesses it, and the visibility threshold removes most of those points.

![Smallest knee angle by model, from 3D positions and from the image](figures/model_spread.png)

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
uv run python scripts/run_pipeline.py --video my_squat.mp4 --start 5 --end 19.7   # analyse another recording
```

The text in the notebook describes the recording below, so update it after analysing another one.

## Footage

Our own phone recording: four back squats with an empty bar, filmed from the right side with the phone on the floor
(14.7 s, 1080 × 1920 px, 30 fps). It shows a recognisable person, so neither the footage nor the annotated video is
part of this repository.
`src/squat_pose/pose.py` is based on starter code provided with the course assignment.
