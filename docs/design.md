# Design

**Goal.** Take short recordings of a barbell squat, with an empty and a loaded bar, find 33 body landmarks with a pretrained model
(MediaPipe Pose Landmarker), express them in metres in our own coordinate system four times per second,
and judge whether the knee angle can be trusted when comparing repetitions.

## Decisions

| Topic | Choice | Why |
|---|---|---|
| Movement | back squat: 4 repetitions with an empty bar (the last two with a pause), 6 with plates | repetitions are easy to separate by knee angle; two loads show what the plates change |
| Camera | static, to the right of the athlete, on the floor | the knee moves across the image instead of towards the camera |
| Angle | right hip – knee – ankle, from 3D positions and from the image | defines squat depth; the left leg is hidden behind the right one |
| Model | `heavy` | limb lengths vary less than in `full`, which puts the right knee in the middle of the thigh in some frames |
| Tracked point | empty bar: right wrist; loaded: right hip relative to the right ankle | the hand stays on the bar, so its height approximates bar height; the plate hides the hand, but not the hip |
| Depth check | lowest edge of the dark shorts in the image | does not use the knee angle, so it shows how much of the angle spread is measurement error |
| Sampling | 0.25 s, plus every frame for comparison | shows how much 4 samples per second miss |
| Two recordings | separate results, figures and notebooks, one shared code base | each analysis stays complete, and both use the same method |
| Footage | our own, kept outside the repository | privacy of the recorded person |

## Coordinate system

Origin on the floor below the hip centre. `x` points right in the image, `y` away from the camera,
`z` up; all in metres. The origin moves with the hips, so coordinates describe posture, not travel.
MediaPipe gives `x` right, `y` down, `z` away from the camera with the origin at the hip centre, hence
`x = x_mp`, `y = z_mp`, `z = y_floor - y_mp`, where `y_floor` is the lowest visible foot landmark.

## Pipeline

`<name>.mp4` → `pose.py` (landmarks, annotated video) → `silhouette.py` (edge of the shorts) → `coordinates.py`
(positions in metres) → `analysis.py` (angles, repetitions, depth, checks). Only the first step runs the model, and only
the first two need the recording.

## Out of scope

Training models, multiple athletes, real-time processing.
