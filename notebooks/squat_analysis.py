# %% [markdown]
# # Barbell squat: can we trust the knee angle?
#
# We locate 33 body landmarks in a squat recording with MediaPipe Pose Landmarker, express them in metres
# four times per second, and check whether the knee angle is good enough to compare repetitions.
#
# The recording is not ours and its licence does not allow publishing it, so this notebook starts from the
# stored landmarks in `results/`. They were produced by `scripts/run_pipeline.py`.
# %%
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path("..")
sys.path.insert(0, str(ROOT / "src"))
from squat_pose import plots
from squat_pose.analysis import (compare_repetitions, find_repetitions, joint_angle, largest_jumps,
                                 point, segment_length)
from squat_pose.coordinates import check_sampling, to_team_frame

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
summary = json.loads((RESULTS / "run_summary.json").read_text())
detections = pd.read_csv(RESULTS / "detections.csv")
every_frame = {m: pd.read_csv(RESULTS / f"detections_all_{m}.csv.gz") for m in ("full", "heavy")}
summary["clip"]
# %% [markdown]
# ## 1. Recording, movement and coordinate system
#
# | | |
# |---|---|
# | Movement | back squat with a pause at the bottom, 260 kg, 5 repetitions |
# | Source | [YouTube video](https://www.youtube.com/watch?v=YI-CU9_GUd4), 0:11–0:49 |
# | Licence | standard YouTube licence; the footage is not redistributed here |
# | Camera | static, in front of the athlete |
# | Angle | hip – knee – ankle, expected 40–180° |
# | Tracked point | right wrist, which stays on the bar; expected height 0.6–1.6 m |
#
# The origin lies on the floor below the hip centre. `x` points right in the image, `y` away from the camera
# and `z` up, all in metres. The origin moves with the hips, so the coordinates describe posture.
# %%
positions = to_team_frame(detections, min_visibility=0.5)
fig = plots.plot_coordinate_system(positions, time=1.0)
fig.savefig(FIGURES / "coordinate_system.png", dpi=150)
plt.show()
# %% [markdown]
# ## 2. Choosing the model
#
# Both models ran on the same first 15 seconds.
# %%
pd.DataFrame(summary["test_15_s"]).T
# %% [markdown]
# In a preliminary check of three frames (1.0, 3.8 and 9.8 s) both models placed all 12 main joints correctly in the
# image. `full` is about three times faster and its shin length, which should be constant, varies less, so we use `full`.
# %%
all_positions = {m: to_team_frame(d) for m, d in every_frame.items()}
pd.DataFrame({m: {f"{side} shin, std [m]": segment_length(p, f"{side[0]}_knee", f"{side[0]}_ankle").std()
                  for side in ("right", "left")} for m, p in all_positions.items()}).round(3)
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
# All 152 moments are present (4 × 38 s) with no gap. The visibility threshold of 0.5 rejects nothing, so
# visibility does not warn us about any of the errors described below.
#
# **One value by hand.** At 10.50 s the right knee has `y = -0.140` and the lowest foot landmark, the toes of the left
# foot, has `y = 0.332`. The knee height is `z = 0.332 - (-0.140) = 0.472 m`, the same as in `positions.csv`.
# %%
moment = detections[detections.time == 10.5].set_index("point").y
z_by_hand = moment[["l_heel", "r_heel", "l_foot_index", "r_foot_index"]].max() - moment["r_knee"]
z_in_file = positions[(positions.time == 10.5) & (positions.object == "p1_r_knee")].z.item()
print(f"by hand {z_by_hand:.3f} m, in the file {z_in_file:.3f} m")
pd.DataFrame({side: segment_length(positions, f"{side[0]}_knee", f"{side[0]}_ankle").loc[[1.0, 10.5, 20.5]]
              for side in ("right", "left")}).round(3).rename_axis("time")
# %% [markdown]
# The right shin measures 0.376 m standing (1.0 s), 0.319 m at the bottom (10.5 s) and 0.368 m standing again
# (20.5 s). Bones do not shrink by 15%, so the model is wrong here, most likely in depth, because the knee moves
# towards the camera. The side view above shows a similar error: the wrists appear about 0.3 m in front of the
# shoulders, although the hands hold a bar that rests behind the neck.
#
# ## 4. Repetitions
# %%
hip_knee_ankle = {s: (f"{s[0]}_hip", f"{s[0]}_knee", f"{s[0]}_ankle") for s in ("right", "left")}
angle = joint_angle(positions, *hip_knee_ankle["right"])
angle_all = joint_angle(all_positions["full"], *hip_knee_ankle["right"])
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
# %% [markdown]
# Each repetition has a descent, a pause at the bottom and an ascent that ends with a quick knee extension.
# The two largest jumps (19.25 and 36.75 s) are such extensions. In the every-frame data the angle rises smoothly there,
# so the cause is fast movement between two samples, not a lost landmark.
#
# Both ranges fit the expectations. Four samples per second miss the smallest angle by at most 0.6° for the right
# knee, because the athlete pauses at the bottom. Without a pause the error would be larger.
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
# A correct place in the image says nothing about depth. For that we compare two models and two legs.
# %%
minima = pd.DataFrame([
    {"side": side, "model": model, "repetition": n, "angle": a}
    for side, joints in hip_knee_ankle.items() for model, pos in all_positions.items()
    for n, a in compare_repetitions(angle_all, joint_angle(pos, *joints),
                                    find_repetitions(angle_all)).min_all_frames.items()])
minima.round(1).to_csv(RESULTS / "model_comparison.csv", index=False)
fig = plots.plot_model_spread(minima)
fig.savefig(FIGURES / "model_spread.png", dpi=150)
plt.show()
table = minima.pivot(index="repetition", columns=["side", "model"], values="angle")
print("spread between repetitions:", (table.max() - table.min()).round(1).to_dict())
table.round(1)
# %% [markdown]
# ## Answer for the coach
#
# The recording shows that all five repetitions reached a similar, very deep position. The first one was probably the
# shallowest, because both models and both legs agree on that, but they disagree on which one was deepest. The right knee
# differs between repetitions by 2.3°, while switching the model changes it by 7.5–11.4°.
# The first limitation is depth: the camera stands in front, so the knee moves towards it and the model has to guess the
# distance, which is also why the shin appears 15% shorter at the bottom. The second is the sampling rate: 4 samples per
# second are enough here only because of the pause. The first thing to fix is the camera position: film from the side,
# at hip height, with the whole body in the frame. Then sample every frame.
