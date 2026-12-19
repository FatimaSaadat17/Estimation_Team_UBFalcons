# Task 3: Cone association and mapping

**Group 02 · Estimation & Mapping · Sprint 28 Nov – 12 Dec 2026 · Owner: Moazzam**

Goal from the task plan: *make the cone map stable and useful for Planning, by testing different cone-association methods and connecting the map to the estimated vehicle pose.*

> All results come from the **synthetic Week 1 simulator plus focused test scenarios**, not from FSDS/EUFS or the real car. The "estimated pose" is the team's **Week 1 EKF-SLAM**, standing in until Fateen's Task 2 output is available in the agreed format (see `docs/pose_interface.md`).

---

## Quick start

From this folder (`task3_cone_association/`):

```bash
pip install -r requirements.txt
python -m pytest -q                 # 26 tests
python scripts/run_task3.py         # all scenarios, metrics, figures -> results/  (~25 s)
```

Every scenario uses fixed random seeds, so the numbers below are reproduced exactly.

## Watch the map being built

![The cone map being built scan by scan: method A (left) fills with red duplicates, method C (right) stays close to the 46 real cones](results/mapping_animation.gif)

One lap of the Week 1 track (high noise, estimated pose), replayed scan by scan with **method A (left)** and **method C (right)**.
- **Faint rings:** the real cones.
- **Arrow and grey line:** the car's estimated pose and path.
- **Thin lines:** the cones detected in the current scan.
- **Filled dots:** published cones.
- **Hollow grey dots:** tentative cones, not yet seen 3 times.
- **Red X:** a duplicate.

The counters under each panel update live.

```bash
python scripts/animate_mapping.py            # remake results/mapping_animation.gif (~1 min)
python scripts/animate_mapping.py --show     # play it live in a window
python scripts/animate_mapping.py --setting base --pose dr --methods A B C   # other cases
```

---

## Checklist against the task plan

| Task plan item | Where |
|---|---|
| Check the Week 1 mapping output, confirm the frame conventions | [Week 1 check](#1-week-1-check-and-frame-conventions), `test_frame_convention_y_is_left_and_yaw_ccw` |
| Prepare at least two matching rules | Methods **A** and **B** (plus **C** = B with tightened map logic), `cone_mapping/cone_map.py` |
| Test cases: repeated sightings, close-together cones, noisy positions, missed detections | `cone_mapping/scenarios.py` (plus spurious detections and the full Week 1 track) |
| Coordinate with Fateen on the pose input | `docs/pose_interface.md`, `interfaces.PoseEstimate`, `scripts/map_from_csv.py` |
| Run the comparison, measure duplicates and incorrect associations | `results/metrics_all.csv`, figures 01–04 |
| Choose the more reliable method, tighten the map logic | [Choice](#5-choice-method-c), `results/parameter_sweep.csv`, `results/ablation.csv` |
| Connect the map to the estimated pose | `scenarios.ekf_poses` + `scripts/map_from_csv.py`, figure 08 |
| Map plots and summary figures | `results/fig01`–`fig10`, animation `results/mapping_animation.gif` |
| Hand the map format to Zayd | `docs/map_interface.md`, `results/map_track_*_ekf.json` |

---

## 1. Week 1 check and frame conventions

- The Week 1 code is copied unchanged into `../week1_baseline/`. Its 15 tests pass, and it reproduces the Week 1 report: the simple map gives 78 cones for 46 real ones (dead-reckoning pose), and EKF-SLAM gives 110 under high noise.
- Frames confirmed and used here without change: **`map`** (fixed to the track, origin = start pose, +X forward at start, +Y left, yaw counter-clockwise positive, radians) and **`base_link`** (car: +X forward, +Y left). Detections arrive as range and bearing in `base_link`.
- Why Week 1 gets 78 cones: it maps with the dead-reckoning pose (2.8 m error), and with a fixed 0.9 m matching distance, sightings that drifted further than that become new cones.

## 2. The three methods

Every method applies the same first step to each sighting: convert range and bearing into a position on the map, using the car's pose. They differ in **how they decide whether a sighting is a cone we already have**.

| | Method | In plain words |
|---|---|---|
| **A** | **Nearest neighbour** (the Week 1 rule) | Same colour, and closer than a fixed **0.9 m**: it's the same cone. Closest pairs are matched first, each cone at most once per scan. The position is the average of all sightings. |
| **B** | **Global nearest neighbour with Mahalanobis gating** | Every sighting gets an **uncertainty ellipse** (sensor noise, plus how unsure the estimator is about the car's pose). "Close enough" becomes a statistical test (99 %) instead of a fixed distance: far, uncertain sightings get a bigger allowance, and near, precise ones a smaller one. All sightings in a scan are matched **together** (Hungarian algorithm), so one bad early choice can't push the others into wrong matches. Positions are fused with a Kalman-style weighted average: precise sightings count more. |
| **C** | **B + tightened map management** | (1) A cone must be seen **3 times** before it's published. One-off false detections never reach Planning. (2) An unconfirmed cone not seen again within **20 steps** (4 s) is dropped. (3) Two same-colour entries that are statistically the same place are **merged**, *unless they were ever seen in the same scan* (then they really are two cones). |

Code: `cone_mapping/cone_map.py`. The three methods are three settings of one `ConeMapper` class (`method_a()`, `method_b()`, `method_c()`).

## 3. Test scenarios

**Focused scenarios** (a 40 m straight, 16 cones in pairs every 5 m, car at 4 m/s, scans at 5 Hz):

| Scenario | What it stresses |
|---|---|
| `repeated_sightings` | Each cone seen about 20 times with normal noise (0.16 m range, 1.5° bearing) |
| `close_together` | Extra cones **1.0 m** and **0.6 m** from a same-colour cone, and **0.3 m** from an other-colour cone |
| `noisy_positions` | Range noise 0.30 m, bearing 3°, pose noise 0.15 m / 2° |
| `missed_detections` | Each visible cone detected only **40 %** of the time |
| `spurious_detections` | On average **1 false detection per scan** (relevant to Perception's YOLO detector) |

**Full Week 1 track** (46 cones, one lap): 3 noise settings (`base`, `high_noise`, `dropout`) × 3 pose sources:
- `truth`: perfect pose (the best a mapper could do)
- `ekf`: estimated pose with its covariance, corrected by cone observations
- `dr`: dead reckoning only (drifts)

## 4. How the maps are scored

Ground truth is used **only for scoring**. A test proves that hiding the true cone ids doesn't change the map (`test_mapper_never_uses_truth_ids`).
- **Duplicate:** one real cone appears more than once in the published map.
- **False cone:** a published cone made only from false detections.
- **Missed cone:** a real cone that was seen but isn't in the published map.
- **Incorrect association:** a sighting that ended up in the wrong map cone, either a different real cone (merge) or a duplicate entry (split).
- **Map position error:** RMSE between each published cone and its real position.

## 5. Results

### Overall (5 focused scenarios + 6 full-track runs with a truth or EKF pose)

| | Duplicates | False cones | Missed | **Total map errors** | Incorrectly associated sightings (mean) |
|---|---|---|---|---|---|
| A: nearest neighbour | 246 | 47 | 0 | **293** | 12.6 % |
| B: GNN Mahalanobis | 35 | 48 | 0 | **83** | 1.5 % |
| C: GNN + map management | 5 | 0 | 6 | **11** | 0.3 % |

### Per scenario: map errors (duplicates + false + missed)

| Scenario | A | B | C |
|---|---|---|---|
| repeated sightings | 3 | 1 | 1 |
| close together | 3 | 0 | 1 |
| noisy positions | 28 | 2 | 2 |
| missed detections | **0** | 2 | 1 |
| spurious detections | 51 | 51 | 1 |
| track, base, EKF pose | 13 | 0 | 0 |
| track, high noise, EKF pose | 84 | 8 | 3 |
| track, dropout, EKF pose | 9 | 2 | 1 |

### Full track: cones in the published map (46 real)

| Pose \ noise | base A / B / C | high noise A / B / C | dropout A / B / C |
|---|---|---|---|
| perfect | 59 / 52 / **46** | 125 / 51 / **47** | 56 / 52 / **46** |
| estimated (EKF) | 59 / 46 / **46** | 130 / 54 / **49** | 55 / 48 / **47** |
| dead reckoning | 77 / 54 / 54 | 148 / 58 / 56 | 73 / 54 / 50 |

For comparison, the Week 1 EKF-SLAM's own map had **110** cones in the high-noise run. Fed that same EKF's pose, method C publishes **49**.

### What each part of C contributes (`results/ablation.csv`)

| Configuration | Duplicates | False | Missed | Total |
|---|---|---|---|---|
| A (Week 1 rule) | 246 | 47 | 0 | 293 |
| B | 35 | 48 | 0 | 83 |
| B + merge only | 21 | 48 | 0 | 69 |
| B + confirmation only | 7 | 0 | 6 | 13 |
| **C (both)** | **5** | **0** | **6** | **11** |

The statistical matching (A → B) removes most duplicates. The 3-sighting confirmation removes **all** false cones. Merging adds a small further gain (it changes the result in 2 of 14 runs).

### Figures (`results/`)
| | |
|---|---|
| `fig01_focused_map_errors.png` | Map errors per focused scenario |
| `fig02_focused_association_errors.png` | Incorrect association rate per focused scenario |
| `fig03_track_cone_counts.png` | Full track: cones in the map vs the 46 real ones |
| `fig04_track_association_errors.png` | Full track: incorrect association rate |
| `fig05_maps_high_noise_ekf.png` | Map plots A/B/C, high noise, estimated pose |
| `fig06_maps_close_together.png` | Map plots of the close-together cones |
| `fig07_maps_spurious.png` | Map plots with false detections |
| `fig08_pose_source_effect.png` | Same mapper, three pose sources |
| `fig09_map_size_over_time.png` | Map size during a lap vs real cones seen so far (stability) |
| `fig10_parameter_sweep.png` | Method C settings tried |

## 6. Choice: method C

**Method C is the selected method.** It has the fewest map errors overall (11 vs 83 for B and 293 for A), no false cones, the lowest incorrect-association rate, and a map size that tracks the real number of cones during the lap (figure 09).

Its settings (`min_hits=3`, `tentative_timeout=20`, `merge=True`) were chosen by trying 32 combinations (`results/parameter_sweep.csv`). The best few are within 2 errors of each other, so the result does not depend on one lucky setting.

**Trade-offs and honest notes**
- **Missed cones (6 in total):** a cone seen **fewer than 3 times** is never published. Five of the six are the first cone pair at 3 m, which the car passes within a few scans (seen 1–2 times). The sixth is in the 40 %-detection scenario (seen twice). On a real run, the car sits at the start line and sees the first cones many times before moving. Planning should still know that a brand-new cone appears about 3 scans (~0.6 s) after its first sighting.
- **Missed detections:** with only 40 % detection, the simple rule A happened to score 0 errors and B scored 2. C scores 1.
- **The settings were tuned on the same scenarios they are scored on**, so there is a real risk of overfitting. They should be re-checked on real recorded data.
- **Reported cone uncertainty is floored at 0.1 m.** Pose errors are correlated over time, so the true uncertainty never shrinks as far as a naive fusion would claim.
- **Cost:** a full lap with method C maps in about 0.1 s in Python. Matching is done per scan over nearby cones, which is fine for 50–150 cones.

## 7. The pose matters more than the matching rule

Figure 08 shows the **same mapper (C)** fed three poses (base noise):

| Pose | Map cones (46 real) | Map position error |
|---|---|---|
| perfect | 46 | 0.08 m |
| estimated (EKF, corrected by cones) | 46 | 0.16 m |
| dead reckoning | 54 | **2.80 m** |

Good association stops drift from **multiplying** cones (77 → 54), but it can't remove the drift itself. **The map is only as good as the pose.** If the Task 2 EKF has no observation update (speed and yaw rate only), it will drift like dead reckoning. This is flagged to Fateen in `docs/pose_interface.md`.

## 8. Hand-overs

- **From Fateen (pose):** `docs/pose_interface.md`. CSV `step, t, x, y, yaw` plus a 3×3 covariance; `scripts/map_from_csv.py` builds the map from it.
- **To Zayd (map):** `docs/map_interface.md`. JSON/CSV with `id, x, y, colour, covariance, n_observations`, frame `map`; examples in `results/map_track_*_ekf.json`. Includes a suggested ROS 2 message mapping.

## 9. Week 4 check: Method C with the Task 2 estimator (19 Dec)

The plan asked for Method C to be reproduced with the Task 2 exports, using the `source = task2` rows of `task2/results/maps.csv` (the `ekf` rows there are the older Week 1 estimator).

```bash
python scripts/reproduce_task2_maps.py --task2-results ../task2/results    # ~5 s, exit code 0 = reproduced
```

It checks that the detections match Task 2's, runs Method C on Task 2's `poses.csv`, scores the map against the true cones, then compares every score with `maps.csv` and the cones with each saved `map.json`. Result (`results/task2_reproduction.csv`): **all three runs match exactly.**

| Run | Cones (46 real) | Duplicates | False | Missed | Cone position RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 46 | 0 | 0 | 0 | 0.314 m |
| high_noise | 46 | 0 | 0 | 0 | 0.377 m |
| dropout | 46 | 0 | 0 | 0 | 0.220 m |

With the Week 1 EKF, high noise gave 49 cones (3 duplicates). With the Task 2 estimator it gives a clean 46: a better pose removed the remaining duplicates (section 7). Synthetic data only.

Also fixed: `map_from_csv.py` now writes `stamp` = pose time of the last scan applied and `seq` = number of scans applied, as Zayd's map contract asks. Before, it wrote the last pose's time and step. The `map.json` files already saved in `task2/results` still have the old `seq` until Task 2's `validate.py` is rerun.

## 10. Next steps

1. Week 5: feed the poses and associated cones into GraphSLAM, freeze the Trackdrive map after lap 1 and clear it before each Autocross run (T4.4.2).
2. Week 5: compare Method C with the simulator's existing gating on the same fault scenarios and seeds, using the evaluator's keep rule.
3. The map leaves Estimation as `falcons_msgs/ConeMap` (see Zayd's Week 3 publisher).
4. Try the mapper with cone detections from Perception's real detector (false-detection rate, range-dependent noise).

## Files

```
task3_cone_association/
├── cone_mapping/
│   ├── interfaces.py     pose input / map output formats (hand-over points)
│   ├── cone_map.py       the mapper: methods A, B, C
│   ├── scenarios.py      repeatable test scenarios + pose sources
│   └── evaluation.py     scoring against ground truth (evaluation only)
├── scripts/
│   ├── run_task3.py      run everything, write results/ and figures
│   ├── animate_mapping.py  watch the map being built (GIF or live window)
│   ├── map_from_csv.py   build a map from estimator pose CSV + detections CSV
│   └── reproduce_task2_maps.py  Week 4 check against Task 2's maps.csv
├── tests/test_task3.py   26 tests
├── docs/                 map_interface.md (Zayd), pose_interface.md (Fateen)
└── results/              metrics CSV/JSON, figures, example map exports
```
