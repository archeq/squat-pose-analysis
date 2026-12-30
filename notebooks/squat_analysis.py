# %% [markdown]
# # Barbell squat: can we trust the knee angle?
#
# We locate 33 body landmarks in two squat recordings with MediaPipe Pose Landmarker, express them in metres four times per
# second, and check whether the knee angle is good enough to compare repetitions. The first recording shows an empty bar, the second
# one 120 kg.
#
# The recordings show a recognisable person and are not published, so this notebook starts from the stored landmarks in
# `results/empty_bar/` and `results/loaded/`. They were produced by `scripts/run_pipeline.py`.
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

NAMES = {"empty_bar": "empty bar", "loaded": "120 kg"}
RESULTS = {n: ROOT / "results" / n for n in NAMES}
FIGURES = {n: ROOT / "figures" / n for n in NAMES}
summary = {n: json.loads((RESULTS[n] / "run_summary.json").read_text()) for n in NAMES}
detections = {n: pd.read_csv(RESULTS[n] / "detections.csv") for n in NAMES}
every_frame = {n: {m: pd.read_csv(RESULTS[n] / f"detections_all_{m}.csv.gz") for m in ("full", "heavy")}
               for n in NAMES}
pd.DataFrame({NAMES[n]: summary[n]["clip"] for n in NAMES}).round(2)
# %% [markdown]
# ## 1. Recordings, movement and coordinate system
#
# | | Empty bar | 120 kg |
# |---|---|---|
# | Movement | back squat, 4 repetitions: two fast ones and two with a pause at the bottom | back squat, 6 repetitions without a pause |
# | Load | 20 kg bar | 20 kg bar and 50 kg of plates on each side |
# | Place in the session | first set, warm-up | last set, after 3 × 60 kg, 8 × 110 kg and 8 × 120 kg |
# | Length | 14.7 s | 34.9 s |
# | Camera | static, on the floor, to the right of the athlete | static, low but slightly higher, to the right and slightly in front |
# | Tracked point | right wrist, which stays on the bar; expected height 0.6–1.6 m | right hip, because the plate hides the wrist; expected height 0.3–1.0 m |
#
# Both are our own phone recordings of the same athlete, 1080 × 1920 px, 30 fps, not redistributed here. In both we measure
# the angle hip – knee – ankle of the right leg, expected between 40° and 180°.
#
# The origin lies on the floor below the hip centre. `x` points right in the image, `y` away from the camera
# and `z` up, all in metres. The origin moves with the hips, so the coordinates describe posture. For the same reason the hip track
# is drawn relative to the ankle, which stays in place. The gaps in the skeletons below are landmarks of the hidden left side,
# rejected by the visibility threshold (section 3).
# %%
positions = {n: to_team_frame(detections[n], min_visibility=0.5) for n in NAMES}
for n in NAMES:
    fig = plots.plot_coordinate_system(positions[n], time=1.0, text={"camera": f"Camera view, {NAMES[n]}"})
    fig.savefig(FIGURES[n] / "coordinate_system.png", dpi=150)
    plt.show()
# %% [markdown]
# ## 2. Choosing the model
#
# Both models ran on the first 15 seconds. The empty-bar recording is slightly shorter, so there the test covers all of it.
# %%
pd.concat({NAMES[n]: pd.DataFrame(summary[n]["test_15_s"]).T for n in NAMES})
# %% [markdown]
# In three frames of each recording we counted the correct ones among 12 main joints.
#
# | | `full` | `heavy` | Difference |
# |---|---:|---:|---|
# | Empty bar (1.0, 2.4 and 8.4 s) | 29 of 36 | 30 of 36 | in the fast ascent `full` puts the right knee in the middle of the thigh |
# | 120 kg (1.0, 4.8 and 13.3 s) | 25 of 36 | 25 of 36 | at the bottom `full` makes the same knee error, `heavy` loses the right wrist while the athlete stands |
#
# With an empty bar all other errors are on the hidden left side, and the visible right side is correct while the athlete stands and
# moves down. The knee decides about our angle and the wrist does not. The thigh and the shin should also have a constant length, and both
# vary less in `heavy`. It needs almost three times as long, which does not matter for recordings this short, so we use `heavy`.
# %%
all_positions = {n: {m: to_team_frame(d) for m, d in every_frame[n].items()} for n in NAMES}
pd.DataFrame({(NAMES[n], m): {"right thigh, std [m]": segment_length(p, "r_hip", "r_knee").std(),
                              "right shin, std [m]": segment_length(p, "r_knee", "r_ankle").std()}
              for n in NAMES for m, p in all_positions[n].items()}).round(3)
# %% [markdown]
# ## 3. Positions and checks
# %%
for n in NAMES:
    positions[n].to_csv(RESULTS[n] / "positions.csv", index=False, float_format="%.3f")
    print(f"{NAMES[n]}: rejected as poorly visible {(detections[n].visibility < 0.5).mean():.1%},",
          "sampling:", check_sampling(positions[n].time))
positions["loaded"].head(3)
# %% [markdown]
# All moments are present in both files (59 and 140, four per second) with no gap. The threshold of 0.5 rejects 25% of the rows
# with an empty bar and 18% with 120 kg, almost all of them on the left side. The left elbow and wrist fall below it at every
# moment in both recordings, the left knee at all 59 moments and at 131 of 140. From the right leg it rejects only one heel landmark (empty bar). The left
# leg is therefore not used below.
#
# The threshold does not catch the right wrist in the 120 kg set. It passes at every moment, although the plate often hides it
# (section 5). Visibility is the model's own estimate and not a measure of correctness.
#
# **One value by hand.** The height of the right knee is the lowest foot landmark (the toes of the right foot) minus the knee.
# With an empty bar at 7.75 s this gives `0.270 - (-0.048) = 0.318 m`, with 120 kg at 4.75 s `0.395 - 0.023 = 0.372 m`. Both agree
# with `positions.csv`.
# %%
for n, t in (("empty_bar", 7.75), ("loaded", 4.75)):
    moment = detections[n][detections[n].time == t].set_index("point").y
    by_hand = moment[["l_heel", "r_heel", "l_foot_index", "r_foot_index"]].max() - moment["r_knee"]
    in_file = positions[n][(positions[n].time == t) & (positions[n].object == "p1_r_knee")].z.item()
    print(f"{NAMES[n]}, {t} s: by hand {by_hand:.3f} m, in the file {in_file:.3f} m")
shin = {n: segment_length(positions[n], "r_knee", "r_ankle") for n in NAMES}
pd.DataFrame({NAMES[n]: {"standing": shin[n].loc[1.0], "bottom": shin[n].loc[t], "standing again": shin[n].loc[last],
                         "shortest": shin[n].min(), "longest": shin[n].max(), "std": shin[n].std()}
              for n, t, last in (("empty_bar", 7.75, 14.5), ("loaded", 4.75, 34.5))}).round(3).rename_axis("right shin [m]")
# %% [markdown]
# At the three chosen moments the right shin differs by at most 3% with an empty bar and 5% with 120 kg. It does not get shorter at
# the bottom, because the knee moves across the image and not towards the camera. The plates do not disturb the shin.
#
# ## 4. Repetitions
# %%
JOINTS = ("r_hip", "r_knee", "r_ankle")
angle = {n: joint_angle(positions[n], *JOINTS) for n in NAMES}
angle_all = {n: joint_angle(all_positions[n]["heavy"], *JOINTS) for n in NAMES}
windows = {n: find_repetitions(angle_all[n]) for n in NAMES}
repetitions = {n: compare_repetitions(angle[n], angle_all[n], windows[n]) for n in NAMES}
jumps = {n: largest_jumps(angle[n]) for n in NAMES}
wrist = point(positions["empty_bar"], "r_wrist")
hip = point(positions["loaded"], "r_hip")
track = {"empty_bar": wrist, "loaded": hip - point(positions["loaded"], "r_ankle")}
text = {"empty_bar": {"angle_title": "Right knee angle, empty bar"},
        "loaded": {"angle_title": "Right knee angle, 120 kg", "bottom": "rep {n}: {v:.0f}°", "track": "Right hip track",
                   "x": "x from the ankle [m]", "z": "z from the ankle [m]"}}
for n in NAMES:
    fig = plots.plot_technique(angle[n], angle_all[n], repetitions[n], jumps[n], track[n], text[n])
    fig.savefig(FIGURES[n] / "technique.png", dpi=150)
    plt.show()
    repetitions[n].round(1).to_csv(RESULTS[n] / "repetitions.csv")
    print(f"{NAMES[n]}: knee angle {angle[n].min():.0f}–{angle[n].max():.0f}°, jumps:", jumps[n].round(1).to_dict())
print(f"wrist height {wrist.z.min():.2f}–{wrist.z.max():.2f} m, hip height {hip.z.min():.2f}–{hip.z.max():.2f} m")
# %%
table = pd.concat({NAMES[n]: repetitions[n].assign(
    below_120_s=repetitions[n].end - repetitions[n].start,
    largest_loss=sampling_loss(angle_all[n], windows[n])) for n in NAMES}, names=["recording"])
table.round(1)
# %% [markdown]
# **Empty bar.** Repetitions 1 and 2 are fast: the knee stays below 120° for about 0.9 s. Repetitions 3 and 4 have a pause at the
# bottom and take about 1.7 s. The wrist moves down and up, and also forward by about 0.2 m, because the origin follows the hips, which
# move back in the descent. Its height fits the expected range. The smallest angle, 38°, is slightly below the expected 40°.
#
# **120 kg.** Each repetition is a descent, a short turn and an ascent, with no pause. The set slows down: the knee stays below
# 120° for 1.7 s in repetition 1 and for 2.4 s in repetition 6, and the ascent between 90° and 115° takes 0.6 s and 1.0 s. This fits
# fatigue in the last set of the session. The hip moves down by about half a metre and back by about 0.15 m. The hip height and the
# knee angle fit the expected ranges.
#
# **Jumps.** The two largest changes between samples are descents in both recordings: 2.5 and 5.0 s with an empty bar (the two fast
# repetitions), 12.0 and 23.25 s with 120 kg (repetitions 3 and 5). In the every-frame data the angle falls in every frame there, so the cause is fast movement between two samples,
# not a lost landmark.
#
# **Sampling.** The column `difference` shows what 4 samples per second miss in our files: up to 3.8° in a fast repetition, up to 3.7°
# with 120 kg and at most 0.5° with a pause. That is partly luck. The column `largest_loss` shows the largest loss for any start of
# the sampling: up to 9.0° in a fast repetition, 6.4° with 120 kg and 2.2° with a pause.
#
# ## 5. How far can the angle be trusted?
#
# ### Landmarks in the image
#
# Eight evenly spaced frames from each recording, 12 main joints in each, checked by eye.
# %%
assessment = pd.concat({NAMES[n]: pd.read_csv(RESULTS[n] / "manual_assessment.csv") for n in NAMES}, names=["recording"])
counts = assessment.groupby("recording", sort=False)[["correct", "wrong", "missing"]].sum()
print((counts.correct / counts.sum(axis=1)).map("{:.0%}".format).to_dict())
with pd.option_context("display.max_colwidth", None):
    display(assessment.droplevel(1).set_index("frame", append=True))
# %% [markdown]
# The left elbow and wrist are wrong in all 16 frames. The model draws the hidden arm in front of the body, although the hand holds
# the bar. With an empty bar the elbow even shows behind the back in the standing frames. The visibility threshold rejects both
# landmarks in every sample. With an empty bar there is only one other error: in frame 3 the right elbow shifts onto the upper arm.
#
# The plate adds more errors: the right wrist is wrong in four frames, the right shoulder in two (pulled onto the plate in frames 2
# and 6), and in frame 2 also the right elbow and the left shoulder.
# The hips, knees and ankles look correct in all 16 frames, but the hip joint lies under dark clothing, so its place can be judged
# only roughly.
#
# ### Two models and two ways of measuring
#
# A correct place in the image says nothing about depth. For that we compare two models and two ways of measuring the
# same knee: from the 3D positions, and directly in the image, which needs no depth when the camera stands to the side.
# %%
minima = {}
for n in NAMES:
    angles = {"positions": {m: joint_angle(p, *JOINTS) for m, p in all_positions[n].items()},
              "image": {m: image_angle(d, *JOINTS) for m, d in every_frame[n].items()}}
    minima[n] = pd.DataFrame([
        {"source": source, "model": model, "repetition": k, "angle": a}
        for source, by_model in angles.items() for model, series in by_model.items()
        for k, a in compare_repetitions(angle_all[n], series, windows[n]).min_all_frames.items()])
    minima[n].round(1).to_csv(RESULTS[n] / "model_comparison.csv", index=False)
    fig = plots.plot_model_spread(minima[n], {"positions": f"From 3D positions, {NAMES[n]}",
                                              "image": f"From the image, {NAMES[n]}"})
    fig.savefig(FIGURES[n] / "model_spread.png", dpi=150)
    plt.show()
smallest = {n: minima[n].pivot(index="repetition", columns=["source", "model"], values="angle") for n in NAMES}
for n in NAMES:
    print(f"{NAMES[n]}, spread between repetitions:", (smallest[n].max() - smallest[n].min()).round(1).to_dict())
    for source in ("positions", "image"):
        print(f"   {source}, full minus heavy:", (smallest[n][source].full - smallest[n][source].heavy).round(1).tolist())
pd.concat({NAMES[n]: smallest[n] for n in NAMES}, names=["recording"]).round(1)
# %% [markdown]
# **Empty bar.** In 3D the repetitions differ by 1.0° (`heavy`), while switching the model changes the angle by 7.4–13.0°. In the
# image the models agree to within 2.4° and the repetitions differ by 2.1–4.8°. Starting the same clip half a second earlier moved
# repetition 1 by 1.8° in `heavy` and 4.8° in `full`, so differences of this size mean little.
#
# **120 kg.** In 3D switching the model changes the angle by up to 23.8°. In the image the models differ by up to 5.3° and the
# repetitions by 10.4° (`heavy`) or 13.4° (`full`). Each model and each way of measuring puts the repetitions in a different order.
# Still, the spread looks like a real difference in depth, so we checked it without the knee angle.
#
# ### Depth without the knee angle
#
# The dark shorts stand out against the bright background. In every frame we take the lowest row of the shorts
# (`src/squat_pose/silhouette.py`) and convert it to centimetres above the right ankle, using the shin as the scale. The model only
# tells us where to look for the shorts, where the ankle is and how long the shin is.
# %%
depth = {}
for n in NAMES:
    heavy = every_frame[n]["heavy"]
    edge = pd.read_csv(RESULTS[n] / "shorts_edge.csv", index_col="time").edge_px
    hip_row = image_point(heavy, "r_hip").v
    depth[n] = squat_depth(edge, heavy, all_positions[n]["heavy"], windows[n])
    depth[n]["hip_to_edge_px"] = [edge.loc[s:e].max() - hip_row.loc[s:e].max() for s, e in windows[n]]
    depth[n]["image_angle"] = smallest[n][("image", "heavy")]
    print(f"{NAMES[n]}, spread between repetitions:", (depth[n].max() - depth[n].min()).round(1).to_dict())
pd.concat({NAMES[n]: depth[n] for n in NAMES}, names=["recording"]).round(1)
# %% [markdown]
# **120 kg.** The shorts reach almost the same height in all six repetitions: they differ by 1.9 cm, which corresponds to about 3° in
# the knee. The angle spread of 10.4° is therefore mostly measurement error. The column `hip_to_edge_px` shows where it comes from:
# the hip landmark moves by 44 px (about 6 cm) relative to the shorts, although the pose in the frames is nearly the same.
# Repetition 6 has the smallest angle in the image and is in fact the shallowest one.
#
# **Empty bar.** The hip landmark is stable here (10 px). The shorts went lowest in repetition 2, by about 2 cm, and the other three
# differ by 1.0 cm. The angle in the image from `heavy` gives the same order, but repetitions 1 and 4 are almost level and with four
# repetitions this can be a coincidence.
#
# ## 6. Answer for the coach
#
# The range of the knee angle can be compared only roughly, and with plates on the bar not at all. All ten repetitions were very deep,
# but the angle does not show which one was deepest: with 120 kg it differs by 10.4° in the image, while the edge of the shorts shows
# that the depth changed by only 1.9 cm. The first limitation is where the model places the joints: in 3D switching the model changes the
# angle by up to 13.0° with an empty bar and 23.8° with 120 kg, and with plates the hip landmark, hidden under dark clothing, moves by
# about 6 cm, so every model and method gives a different order of repetitions. The second
# limitation is the sampling rate, because 4 samples per second can miss up to 9.0° in a fast repetition, but only 2.2° with a pause.
# What the coach can use is that the depth of the 120 kg set was even, and that its last repetition was the slowest and 1–2 cm
# shallower than the others. The first thing to fix is the measurement: put a bright marker on the shorts over the hip joint and take the
# angle from the image, in every frame.
#
# ## 7. What the load changed
# %%
comparison = pd.DataFrame({NAMES[n]: {
    "repetitions": len(depth[n]),
    "shortest time below 120° [s]": table.loc[NAMES[n]].below_120_s.min(),
    "longest time below 120° [s]": table.loc[NAMES[n]].below_120_s.max(),
    "depth spread, from the shorts [cm]": depth[n].above_ankle_cm.max() - depth[n].above_ankle_cm.min(),
    "angle spread in the image, heavy [°]": depth[n].image_angle.max() - depth[n].image_angle.min(),
    "largest model difference in the image [°]": (smallest[n].image.full - smallest[n].image.heavy).abs().max(),
    "angle spread in 3D, heavy [°]": smallest[n].positions.heavy.max() - smallest[n].positions.heavy.min(),
    "largest model difference in 3D [°]": (smallest[n].positions.full - smallest[n].positions.heavy).abs().max(),
    "movement of the hip landmark against the shorts [px]": depth[n].hip_to_edge_px.max() - depth[n].hip_to_edge_px.min(),
    "correct landmarks in 8 frames [%]": 100 * counts.correct[NAMES[n]] / counts.loc[NAMES[n]].sum(),
} for n in NAMES}).round(1)
comparison.to_csv(ROOT / "results" / "comparison.csv", index_label="measure")
comparison
# %% [markdown]
# * **With plates the measurement is worse.** The side and the distance of the camera were similar, but with plates the hip landmark
#   moves four times as much, and the angle spread grows from 4.8° to 10.4°.
# * **3D angles depend on the model in both recordings.** In a side view the image is the better source.
# * **A pause at the bottom reduces the sampling loss**, from up to 9.0° to at most 2.2°.
# * **The depth was more even under load:** 1.9 cm in six repetitions against 3.2 cm in four.
#
# The last point fits our experience from training: the technique settles only under load, and balance is harder to keep with an
# empty bar. The heavier the bar, the closer to it lies the common centre of mass of the athlete and the bar, so the body has to take
# a different position. It is not a proof. We have one set of each kind. The empty bar was the first set of the session and 120 kg the last
# one, so warm-up and fatigue differ together with the load. The empty-bar set also mixed two tempos, and its deepest repetition was a
# fast one. We compared only the depth, not the bar path or balance.
#
# ## 8. What these recordings do not show
#
# * **The angles from the empty bar describe an unloaded squat only** and should not be carried over to heavy sets. We chose
#   an empty bar for the first recording, because we expected large plates to cover the head, the shoulder and the arm. The better view of
#   the landmarks came at the cost of conditions unlike real training.
# * **With 120 kg nothing can be said about the wrists, the elbows or the grip.** The plate hides the right arm, and at the bottom also
#   the shoulder. The head stays visible.
# * **The effort is not known.** We know the load but not the athlete's maximum, so we cannot say how heavy 120 kg was for them.
# * **The camera was not in the same place.** With 120 kg it stood slightly higher and slightly in front of the athlete, which makes
#   angles in the image less exact than in a pure side view. We therefore compare the spread within each set and not the absolute height of
#   the shorts.
#
# The next step would be sets with an empty and a loaded bar in the same tempo, with a pause at the bottom of every repetition, plates of
# a smaller diameter, a marker on the hip and the camera in one place, at hip height.
