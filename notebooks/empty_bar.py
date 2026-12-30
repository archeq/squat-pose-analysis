# %% [markdown]
# # Barbell squat: can we trust the knee angle?
#
# We locate 33 body landmarks in a squat recording with MediaPipe Pose Landmarker, express them in metres
# four times per second, and check whether the knee angle is good enough to compare repetitions.
# A set with plates on the bar is analysed in [loaded.ipynb](loaded.ipynb).
#
# The recording shows a recognisable person and is not published, so this notebook starts from the
# stored landmarks in `results/empty_bar/`. They were produced by `scripts/run_pipeline.py`.
# %%
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path("..")
sys.path.insert(0, str(ROOT / "src"))
from squat_pose import plots
from squat_pose.analysis import (compare_repetitions, find_repetitions, image_angle, joint_angle,
                                 largest_jumps, point, sampling_loss, segment_length, squat_depth)
from squat_pose.coordinates import check_sampling, to_team_frame

RESULTS, FIGURES = ROOT / "results" / "empty_bar", ROOT / "figures" / "empty_bar"
summary = json.loads((RESULTS / "run_summary.json").read_text())
detections = pd.read_csv(RESULTS / "detections.csv")
every_frame = {m: pd.read_csv(RESULTS / f"detections_all_{m}.csv.gz") for m in ("full", "heavy")}
summary["clip"]
# %% [markdown]
# ## 1. Recording, movement and coordinate system
#
# | | |
# |---|---|
# | Movement | back squat with an empty bar, 4 repetitions: two fast ones and two with a pause at the bottom |
# | Source | our own phone recording, 14.7 s, 1080 × 1920 px, 30 fps; not redistributed here |
# | Camera | static, on the floor, to the right of the athlete |
# | Angle | hip – knee – ankle, expected 40–180° |
# | Tracked point | right wrist, which stays on the bar; expected height 0.6–1.6 m |
#
# The origin lies on the floor below the hip centre. `x` points right in the image, `y` away from the camera
# and `z` up, all in metres. The origin moves with the hips, so the coordinates describe posture. The gaps in the
# skeleton below are landmarks of the hidden left side, rejected by the visibility threshold (section 3).
# %%
positions = to_team_frame(detections, min_visibility=0.5)
fig = plots.plot_coordinate_system(positions, time=1.0)
fig.savefig(FIGURES / "coordinate_system.png", dpi=150)
plt.show()
# %% [markdown]
# ## 2. Choosing the model
#
# Both models ran on the same recording, which is shorter than the 15 seconds planned for this test.
# %%
pd.DataFrame(summary["test_15_s"]).T
# %% [markdown]
# In a preliminary check of three frames (1.0, 2.4 and 8.4 s) both models placed the visible right side correctly while
# the athlete stood or moved down. During the fast ascent (8.4 s) `full` put the right knee in the middle of the thigh and
# `heavy` did not. The thigh and the shin should have a constant length, and both vary less in `heavy`. It needs almost
# three times as long, which does not matter for a recording this short, so we use `heavy`.
# %%
all_positions = {m: to_team_frame(d) for m, d in every_frame.items()}
pd.DataFrame({m: {"right thigh, std [m]": segment_length(p, "r_hip", "r_knee").std(),
                  "right shin, std [m]": segment_length(p, "r_knee", "r_ankle").std()}
              for m, p in all_positions.items()}).round(3)
# %% [markdown]
#
# ## 3. Positions and checks
# %%
positions.to_csv(RESULTS / "positions.csv", index=False, float_format="%.3f")
print(f"rejected as poorly visible: {(detections.visibility < 0.5).mean():.1%}, "
      f"lowest visibility: {detections.visibility.min():.2f}")
print("sampling:", check_sampling(positions.time))
positions.head(3)
# %% [markdown]
# All 59 moments are present (4 × 14.7 s) with no gap. The threshold of 0.5 rejects 25% of the rows, almost all of them on
# the left side: the left elbow, wrist and knee fall below it at every moment. The body hides the left leg and the left
# hand, and only the elbow shows behind the back when the athlete stands. For the right leg the threshold rejects only one
# heel landmark. The left leg is therefore not used below.
#
# **One value by hand.** At 7.75 s the right knee has `y = -0.048` and the lowest foot landmark, the toes of the right
# foot, has `y = 0.270`. The knee height is `z = 0.270 - (-0.048) = 0.318 m`, the same as in `positions.csv`.
# %%
moment = detections[detections.time == 7.75].set_index("point").y
z_by_hand = moment[["l_heel", "r_heel", "l_foot_index", "r_foot_index"]].max() - moment["r_knee"]
z_in_file = positions[(positions.time == 7.75) & (positions.object == "p1_r_knee")].z.item()
print(f"by hand {z_by_hand:.3f} m, in the file {z_in_file:.3f} m")
segment_length(positions, "r_knee", "r_ankle").loc[[1.0, 7.75, 14.5]].round(3).rename("right shin [m]").to_frame()
# %% [markdown]
# The right shin measures 0.405 m standing (1.0 s), 0.402 m at the bottom (7.75 s) and 0.413 m standing again (14.5 s).
# The largest difference is 3%. Over all 59 moments the length stays between 0.373 and 0.425 m, with a standard deviation
# of 0.011 m and no visible shortening at the bottom, because the knee moves across the image and not towards the camera.
#
# ## 4. Repetitions
# %%
hip_knee_ankle = ("r_hip", "r_knee", "r_ankle")
angle = joint_angle(positions, *hip_knee_ankle)
angle_all = joint_angle(all_positions["heavy"], *hip_knee_ankle)
wrist = point(positions, "r_wrist")
repetitions = compare_repetitions(angle, angle_all, find_repetitions(angle_all))
jumps = largest_jumps(angle)
print(f"knee angle {angle.min():.0f}–{angle.max():.0f}°, wrist height {wrist.z.min():.2f}–{wrist.z.max():.2f} m")
repetitions.round(1).to_csv(RESULTS / "repetitions.csv")
repetitions.round(1)
# %%
fig = plots.plot_technique(angle, angle_all, repetitions, jumps, wrist)
fig.savefig(FIGURES / "technique.png", dpi=150)
plt.show()
jumps.round(1)
# %%
sampling_loss(angle_all, find_repetitions(angle_all)).round(1).rename("largest loss at 4 samples per second [°]").to_frame()
# %% [markdown]
# Repetitions 1 and 2 are fast: the knee stays below 120° for about 0.9 s. Repetitions 3 and 4 have a pause at the bottom
# and take about 1.7 s. The two largest jumps (2.5 and 5.0 s) are the descents of the fast repetitions. In the every-frame
# data the angle falls frame by frame there, so the cause is fast movement between two samples, not a lost landmark.
#
# In this file 4 samples per second miss up to 3.8° of the bend in the fast repetitions and at most 0.5° in the ones with
# a pause. That is partly luck: the table shows the largest loss if sampling had started a few frames later, up to 9.0° in
# a fast repetition and 2.2° with a pause.
# The wrist moves down and up, and also forward by about 0.2 m, because the origin follows the hips, which move back in
# the descent. Its height fits the expected range. The smallest angle, 38°, is slightly below the expected 40°.
#
# ## 5. How far can the angle be trusted?
#
# **Landmarks in the image.** Eight evenly spaced frames, 12 main joints in each. This is a preliminary assessment.
# %%
assessment = pd.read_csv(RESULTS / "manual_assessment.csv")
counts = assessment[["correct", "wrong", "missing"]].sum()
print(f"correct: {counts.correct}/{counts.sum()} = {counts.correct / counts.sum():.0%}")
assessment
# %% [markdown]
# All wrong landmarks are the left elbow and the left wrist. The model draws that arm in front of the body, although the
# hand holds the bar and the elbow shows behind the back in the standing frames. The visibility threshold rejects both
# landmarks in every sample. The right side is correct in
# all eight frames.
#
# A correct place in the image says nothing about depth. For that we compare two models and two ways of measuring the
# same knee: from the 3D positions, and directly in the image, which needs no depth when the camera stands to the side.
# %%
angles = {"positions": {m: joint_angle(p, *hip_knee_ankle) for m, p in all_positions.items()},
          "image": {m: image_angle(d, *hip_knee_ankle) for m, d in every_frame.items()}}
minima = pd.DataFrame([
    {"source": source, "model": model, "repetition": n, "angle": a}
    for source, by_model in angles.items() for model, series in by_model.items()
    for n, a in compare_repetitions(angle_all, series,
                                    find_repetitions(angle_all)).min_all_frames.items()])
minima.round(1).to_csv(RESULTS / "model_comparison.csv", index=False)
fig = plots.plot_model_spread(minima)
fig.savefig(FIGURES / "model_spread.png", dpi=150)
plt.show()
table = minima.pivot(index="repetition", columns=["source", "model"], values="angle")
print("spread between repetitions:", (table.max() - table.min()).round(1).to_dict())
for source in ("positions", "image"):
    print(f"{source}, full minus heavy:", (table[source].full - table[source].heavy).round(1).tolist())
table.round(1)
# %% [markdown]
# **Depth without the knee angle.** The dark shorts stand out against the bright background. In every frame we take the lowest
# row of the shorts (`src/squat_pose/silhouette.py`) and convert it to centimetres above the right ankle, using the shin as the
# scale.
# %%
edge = pd.read_csv(RESULTS / "shorts_edge.csv", index_col="time").edge_px
squat_depth(edge, every_frame["heavy"], all_positions["heavy"], find_repetitions(angle_all)).round(1)
# %% [markdown]
# The shorts went lowest in repetition 2, by about 2 cm, and the other three differ by 1.0 cm. The angle in the image from
# `heavy` gives the same order, but with four repetitions this can be a coincidence.
#
# ## Answer for the coach
#
# The range of the knee angle can be compared only roughly: all four repetitions reached a similar, very deep position, but the
# angle does not show which one was deepest. The first limitation is the depth estimated by the model: in 3D the repetitions differ
# by 1.0° (`heavy`), while switching the model changes the angle by 7.4–13.0°. In the image the models agree to within 2.4°, but the
# repetitions also differ by only 2.1–4.8°, and starting the same clip half a second earlier moved repetition 1 by 1.8° in `heavy`
# and 4.8° in `full`. The second limitation is the sampling rate: 4 samples per second can miss up to 9.0° in a fast repetition, but
# only 2.2° with a pause. The first thing to fix is the measurement: take the angle from the image, in every frame, and for the
# next recording pause at the bottom of every repetition and put the camera at hip height.
#
# ## What this recording does not show
#
# We filmed an empty bar, because in a side view large plates cover the head, the shoulder and the arm. The better view of
# the landmarks came at the cost of conditions unlike real training. In our experience the technique settles only under
# load, and balance is harder to keep with an empty bar. The heavier the bar, the closer to it lies the common centre of mass
# of the athlete and the bar, so the body has to take a different position. The measured angles therefore describe an
# unloaded squat only and should not be carried over to heavy sets. The next step was a loaded set, to check whether the hip,
# knee and ankle are still detected well: see [loaded.ipynb](loaded.ipynb).
