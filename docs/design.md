# Design

**Goal.** Take a short recording of a barbell squat, find 33 body landmarks with a pretrained model
(MediaPipe Pose Landmarker), express them in metres in our own coordinate system four times per second,
and judge whether the knee angle can be trusted when comparing repetitions.

## Decisions

| Topic | Choice | Why |
|---|---|---|
| Movement | back squat with an empty bar, 4 repetitions, the last two with a pause | repetitions are easy to separate by knee angle |
| Camera | static, to the right of the athlete, on the floor | the knee moves across the image instead of towards the camera |
| Angle | right hip – knee – ankle, from 3D positions and from the image | defines squat depth; the left leg is hidden behind the right one |
| Model | `heavy` | limb lengths vary less than in `full`, and a preliminary check of frames found no errors on the visible side |
| Tracked point | right wrist | the hand stays on the bar, so its height approximates bar height |
| Sampling | 0.25 s, plus every frame for comparison | shows how much 4 samples per second miss |
| Footage | our own, kept outside the repository | privacy of the recorded person |

## Coordinate system

Origin on the floor below the hip centre. `x` points right in the image, `y` away from the camera,
`z` up; all in metres. The origin moves with the hips, so coordinates describe posture, not travel.
MediaPipe gives `x` right, `y` down, `z` away from the camera with the origin at the hip centre, hence
`x = x_mp`, `y = z_mp`, `z = y_floor - y_mp`, where `y_floor` is the lowest visible foot landmark.

## Pipeline

`clip.mp4` → `pose.py` (landmarks, annotated video) → `coordinates.py` (positions in metres) →
`analysis.py` (angles, repetitions, checks). Only the first step runs the model.

## Out of scope

Training models, multiple athletes, real-time processing.
