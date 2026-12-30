# %% [markdown]
# # Loaded barbell squat: can we still trust the knee angle?
#
# The same analysis as in [empty_bar.ipynb](empty_bar.ipynb), for a set with plates on the bar. The last section compares
# the two recordings.
#
# The recording shows a recognisable person and is not published, so this notebook starts from the
# stored landmarks in `results/loaded/`. They were produced by `scripts/run_pipeline.py`.
# %%
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path("..")
sys.path.insert(0, str(ROOT / "src"))
from squat_pose import plots
from squat_pose.analysis import (compare_repetitions, find_repetitions, image_angle, image_point,
                                 joint_angle, largest_jumps, point, sampling_loss, segment_length,
                                 squat_depth)
from squat_pose.coordinates import check_sampling, to_team_frame

RESULTS, FIGURES = ROOT / "results" / "loaded", ROOT / "figures" / "loaded"
summary = json.loads((RESULTS / "run_summary.json").read_text())
detections = pd.read_csv(RESULTS / "detections.csv")
every_frame = {m: pd.read_csv(RESULTS / f"detections_all_{m}.csv.gz") for m in ("full", "heavy")}
summary["clip"]
# %% [markdown]
# ## 1. Recording, movement and coordinate system
#
# | | |
# |---|---|
# | Movement | back squat with plates on the bar, 6 repetitions without a pause; the load was not written down |
# | Source | our own phone recording, 34.9 s, 1080 × 1920 px, 30 fps; not redistributed here |
# | Camera | static, on the floor, to the right of the athlete and slightly in front |
# | Angle | hip – knee – ankle, expected 40–180° |
# | Tracked point | right hip, seen from the right ankle; expected height above the floor 0.3–1.0 m |
#
# With an empty bar we tracked the wrist. Here the plate hides it, so we track the hip. The coordinate system is the same:
# the origin lies on the floor below the hip centre, `x` points right in the image, `y` away from the camera and `z` up, in
# metres. This origin moves with the hips, so the track is drawn relative to the ankle, which stays in place.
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
# In a preliminary check of three frames (1.0, 4.8 and 13.3 s) both models placed 25 of 36 main joints correctly. They fail
# in different places. At the bottom (4.8 s) `full` put the right knee in the middle of the thigh and `heavy` found the
# joint. `heavy` lost the right wrist while the athlete stood (1.0 s), which does not affect the knee angle. The thigh and the
# shin should have a constant length, and both vary less in `heavy`, so we use `heavy`.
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
# All 140 moments are present (4 × 34.9 s) with no gap. The threshold of 0.5 rejects 18% of the rows, almost all of them on
# the left side: the left elbow and wrist fall below it at every moment, the left knee at 131 of 140. It does not catch the
# right wrist, which passes at every moment although the plate often hides it (section 5). Visibility is the model's own
# estimate and not a measure of correctness.
#
# **One value by hand.** At 4.75 s the right knee has `y = 0.023` and the lowest foot landmark, the toes of the right
# foot, has `y = 0.395`. The knee height is `z = 0.395 - 0.023 = 0.372 m`, the same as in `positions.csv`.
# %%
moment = detections[detections.time == 4.75].set_index("point").y
z_by_hand = moment[["l_heel", "r_heel", "l_foot_index", "r_foot_index"]].max() - moment["r_knee"]
z_in_file = positions[(positions.time == 4.75) & (positions.object == "p1_r_knee")].z.item()
print(f"by hand {z_by_hand:.3f} m, in the file {z_in_file:.3f} m")
segment_length(positions, "r_knee", "r_ankle").loc[[1.0, 4.75, 34.5]].round(3).rename("right shin [m]").to_frame()
# %% [markdown]
# The right shin measures 0.415 m standing (1.0 s), 0.430 m at the bottom (4.75 s) and 0.435 m standing again (34.5 s).
# The largest difference is 5%. Over all 140 moments the length stays between 0.403 and 0.444 m, with a standard deviation
# of 0.008 m, so the plates do not disturb the shin.
#
# ## 4. Repetitions
# %%
hip_knee_ankle = ("r_hip", "r_knee", "r_ankle")
angle = joint_angle(positions, *hip_knee_ankle)
angle_all = joint_angle(all_positions["heavy"], *hip_knee_ankle)
hip = point(positions, "r_hip")
hip_from_ankle = hip - point(positions, "r_ankle")
windows = find_repetitions(angle_all)
repetitions = compare_repetitions(angle, angle_all, windows)
jumps = largest_jumps(angle)
print(f"knee angle {angle.min():.0f}–{angle.max():.0f}°, hip height {hip.z.min():.2f}–{hip.z.max():.2f} m")
repetitions.round(1).to_csv(RESULTS / "repetitions.csv")
repetitions.round(1)
# %%
fig = plots.plot_technique(angle, angle_all, repetitions, jumps, hip_from_ankle,
                           {"bottom": "rep {n}: {v:.0f}°", "track": "Right hip track",
                            "x": "x from the ankle [m]", "z": "z from the ankle [m]"})
fig.savefig(FIGURES / "technique.png", dpi=150)
plt.show()
jumps.round(1)
# %%
sampling_loss(angle_all, windows).round(1).rename("largest loss at 4 samples per second [°]").to_frame()
# %% [markdown]
# Each repetition is a descent, a short turn at the bottom and an ascent, with no pause. The set slows down: the knee stays
# below 120° for 1.7 s in repetition 1 and for 2.4 s in repetition 6. The ascent slows down between 90° and 115°, for 0.6 s in
# repetition 1 and 1.0 s in repetition 6. The two largest jumps (12.0 and 23.25 s) are the descents
# of repetitions 3 and 5. In the every-frame data the angle falls in every frame there, so the cause is fast movement between
# two samples, not a lost landmark.
#
# In this file 4 samples per second miss up to 3.7° of the bend. The table shows the largest loss for any start of the
# sampling, up to 6.4°. The hip moves down by about half a metre and back by about 0.15 m. Its height and the knee angle fit the
# expected ranges.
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
# The left elbow and wrist are wrong in all eight frames, as with an empty bar. The plate adds new errors: the right wrist is
# wrong in four frames, and in frame 2 also the right elbow and the left shoulder. The hips, knees and ankles look correct in all eight
# frames, but the hip joint lies under dark clothing, so its place can be judged only roughly.
#
# **Two models and two ways of measuring the same knee.**
# %%
angles = {"positions": {m: joint_angle(p, *hip_knee_ankle) for m, p in all_positions.items()},
          "image": {m: image_angle(d, *hip_knee_ankle) for m, d in every_frame.items()}}
minima = pd.DataFrame([
    {"source": source, "model": model, "repetition": n, "angle": a}
    for source, by_model in angles.items() for model, series in by_model.items()
    for n, a in compare_repetitions(angle_all, series, windows).min_all_frames.items()])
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
# In the image the models differ by up to 5.3° and the repetitions by 10.4° (`heavy`) or 13.4° (`full`). That looks like a real
# difference in depth, so we checked it without the knee angle.
#
# **Depth without the knee angle.** The dark shorts stand out against the bright floor. In every frame we take the lowest row
# of the shorts (`src/squat_pose/silhouette.py`) and convert it to centimetres above the right ankle, using the shin as the scale.
# The model only tells us where to look for the shorts, where the ankle is and how long the shin is.
# %%
def depth_check(results):
    every = pd.read_csv(results / "detections_all_heavy.csv.gz")
    metres = to_team_frame(every)
    parts = find_repetitions(joint_angle(metres, *hip_knee_ankle))
    edge = pd.read_csv(results / "shorts_edge.csv", index_col="time").edge_px
    hip_row = image_point(every, "r_hip").v
    knee = image_angle(every, *hip_knee_ankle)
    result = squat_depth(edge, every, metres, parts)
    result["hip_to_edge_px"] = [edge.loc[s:e].max() - hip_row.loc[s:e].max() for s, e in parts]
    result["image_angle"] = [knee.loc[s:e].min() for s, e in parts]
    result["below_120_s"] = [e - s for s, e in parts]
    return result


depth = depth_check(RESULTS)
print("spread between repetitions:", (depth.max() - depth.min()).round(1).to_dict())
depth.round(1)
# %% [markdown]
# The shorts reach almost the same height in all six repetitions: they differ by 1.9 cm, which corresponds to about 3° in
# the knee. The angle spread of 10.4° is therefore mostly measurement error. The column `hip_to_edge_px` shows where it comes from:
# the hip landmark moves by 44 px (about 6 cm) relative to the shorts, although the pose in the frames is nearly the same.
# Repetition 6 has the smallest angle and is in fact the shallowest one.
#
# ## Answer for the coach
#
# The range of the knee angle from this recording cannot be used to compare the repetitions. The angles differ by 10.4° in the
# image and 9.5° in 3D, but the edge of the shorts shows that the depth changed by only 1.9 cm. The first limitation is the hip
# landmark: the joint is covered by dark clothing and the plate hides the torso above it, so each model and each way of measuring
# puts the repetitions in a different order. The second limitation is the sampling rate: 4 samples per second can miss up to
# 6.4° of the bend. What the coach can use is that the depth was even and that the last repetition was the slowest (2.4 s below
# 120°, against 1.7 s in the first). The first thing to fix is the hip: put a bright marker on the shorts over the joint, and then
# take the angle from the image in every frame.
#
# ## Comparison with the empty bar
# %%
both = {"empty bar": depth_check(ROOT / "results" / "empty_bar"), "loaded": depth}
comparison = pd.DataFrame({name: {
    "repetitions": len(t),
    "shortest time below 120° [s]": t.below_120_s.min(),
    "longest time below 120° [s]": t.below_120_s.max(),
    "mean height of the shorts above the ankle [cm]": t.above_ankle_cm.mean(),
    "depth spread, from the shorts [cm]": t.above_ankle_cm.max() - t.above_ankle_cm.min(),
    "angle spread in the image, heavy [°]": t.image_angle.max() - t.image_angle.min(),
    "movement of the hip landmark against the shorts [px]": t.hip_to_edge_px.max() - t.hip_to_edge_px.min(),
} for name, t in both.items()}).round(1)
comparison.to_csv(RESULTS / "comparison.csv", index_label="measure")
comparison
# %% [markdown]
# * **The conclusions for the empty bar still hold.** All four repetitions were very deep, the 3D angle depends on the model, the
#   image is the better source, and a pause reduces the sampling loss. There the hip landmark was stable (10 px), and the angle in
#   the image from `heavy` gives the same order of repetitions as the shorts, although repetitions 1 and 4 are almost level.
# * **With plates the measurement is worse.** The side and the distance of the camera were similar, but with plates the hip landmark
#   moves four times as much, and the angle spread grows from 4.8° to 10.4°.
# * **The depth was more even under load:** 1.9 cm in six repetitions against 3.2 cm in four.
#
# The last point fits our experience from training: the technique settles only under load, and balance is harder to keep with an
# empty bar. The heavier the bar, the closer to it lies the common centre of mass of the athlete and the bar, so the body has to take
# a different position. It is not a proof. We have one set of each kind, the empty-bar set mixed two tempos, and its deepest repetition
# was a fast one. We compared only the depth, not the bar path or balance.
#
# ## What this recording does not show
#
# The load was not written down, so the results cannot be related to the athlete's maximum. The plate hides the right arm at the
# bottom, so nothing can be said about the wrists, the elbows or the grip. The camera stood slightly in front of the athlete, which makes
# angles in the image less exact than in a pure side view. The next step would be sets with an empty and a loaded bar in
# the same tempo, with plates of a smaller diameter, the camera in one place and a marker on the hip.
