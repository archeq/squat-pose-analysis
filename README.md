# Squat pose analysis

Can a pretrained pose model tell a coach which squat was deepest? This project finds 33 body landmarks in short
squat recordings with [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker),
converts them to metres in a floor-based coordinate system, and measures how far the knee angle can be trusted.

A university project for a *sports data analysis* course. The full analysis of two recordings, four squats with an empty bar
and six with 120 kg, is in [notebooks/squat_analysis.ipynb](notebooks/squat_analysis.ipynb).

![Right knee angle over time and the hip track in the 120 kg set](figures/loaded/technique.png)

## Results

| | Empty bar | 120 kg |
|---|---:|---:|
| Repetitions | 4 | 6 |
| Depth spread, from the edge of the shorts | 3.2 cm | 1.9 cm |
| Knee angle spread in the image (`heavy`) | 4.8° | 10.4° |
| Largest difference between the models in the image | 2.4° | 5.3° |
| Largest difference between the models in 3D | 13.0° | 23.8° |
| Movement of the hip landmark against the shorts | 10 px | 44 px |
| Correct landmarks in 8 frames (preliminary) | 83% | 77% |

* **With plates the knee angle cannot rank the repetitions.** The angles differ by 10.4°, but the edge of the shorts, measured
  without the knee angle, shows that the depth changed by only 1.9 cm. The hip landmark is the source of the error.
* **With an empty bar the angle in the image is more stable.** In `heavy` it gives the same order of repetitions as the edge of
  the shorts, but four repetitions, two of them almost level, are too few to rule out a coincidence.
* **3D angles depend on the model**, in both recordings. In a side view it is better to measure the angle in the image.
* **Four samples per second** can miss up to 9.0° of the bend in a fast repetition, and up to 2.2° with a pause at the bottom.
* **High visibility does not mean a correct landmark.** The threshold removes the hidden left arm, but not the right wrist,
  which the plate often hides.
* **The shin is measured well in both recordings.** Its length has a standard deviation of about 0.01 m and it does not get
  shorter at the bottom.
* **The angles from the empty bar describe an unloaded squat only**, because balance is different under load.
* The depth was more even under load. This fits our training experience, but does not prove it: there is one set of each kind,
  the empty bar was the first set of the session and 120 kg the last one, and the tempos differed.

![Smallest knee angle by model in the 120 kg set, from 3D positions and from the image](figures/loaded/model_spread.png)

## Layout

```
src/squat_pose/     pose detection, coordinates, analysis, depth from the silhouette, figures
scripts/            pipeline, notebook builder, local submission builder, anonymity check
notebooks/          notebook source (percent format) and the executed notebook
results/<name>/     landmarks, positions.csv and result tables of each recording
figures/<name>/     figures written by the notebook
docs/design.md      coordinate system and design decisions
tests/              unit tests
```

`<name>` is `empty_bar` or `loaded` (120 kg). `positions.csv` has the columns `object,x,y,z,time`, for example `p1_r_knee`:
person 1, right knee.

## Running

Needs [uv](https://docs.astral.sh/uv/) and `ffmpeg`.

```bash
uv sync
uv run pytest
uv run python scripts/build_notebook.py                # rebuild the notebook from the stored landmarks
uv run python scripts/run_pipeline.py my_squat --video my_squat.mp4 --start 5 --end 19.7   # analyse another recording
```

The text in the notebook describes the recordings below, so a new recording needs its own text. The depth measure expects dark shorts
against a brighter background.

## Footage

Our own phone recordings, filmed from the right side with the phone on or near the floor (1080 × 1920 px, 30 fps): four back
squats with an empty bar (14.7 s) and six with 120 kg (34.9 s). They show a recognisable person, so neither the footage nor the
annotated videos are part of this repository.
`src/squat_pose/pose.py` is based on starter code provided with the course assignment.
