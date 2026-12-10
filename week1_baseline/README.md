# UB Falcons Racing — Group 02: Estimation and Mapping

**Team:** Fateen · Moazzam · Fatima · Zayd  
**Assignment:** AI & Autonomy, Week 1, Tasks 1–4 and Open Challenge  
**Status:** All four basic tasks and a from-scratch 2D landmark EKF-SLAM have been implemented and executed on **synthetic** measurements. A third-party **OpenCV 2D pose-localisation reference was executed** as a known-map comparison; this is not an independent full SLAM package. An additional **FilterPy EKF reference** requires an extra installation and was not executed in the supplied environment. Real FSDS/live simulator testing is not completed because no recorded dataset was attached.

## Quick start

```bash
python -m pip install -r requirements.txt
python scripts/run_all.py
python -m pytest -q
```

Generated figures, CSVs, and JSON metrics are in `results/`; generated measurement logs are in `data/`. All simulations use fixed random seeds. Run from the project root. For faster linear algebra on some systems, optionally export `OPENBLAS_NUM_THREADS=1`.

Executed off-the-shelf geometric localisation comparison (OpenCV robust affine transform estimation):

```bash
python -m pip install -r requirements-opencv.txt
python scripts/compare_opencv_localization.py
```

This benchmark uses an *already surveyed* reference cone map. On our fixed synthetic run it achieved **0.194 m position RMSE**, compared with **0.152 m for unknown-map EKF-SLAM** and **2.796 m for dead reckoning**. It is a legitimate third-party implementation used for geometric 2D localisation, but **OpenCV is a general vision toolkit, not a dedicated full-SLAM package**, and the two problems are not equivalent. Results: `results/opencv_benchmark.json` and `results/07_opencv_reference_comparison.png`.

Additional optional comparison with the separately maintained open-source FilterPy library:

```bash
python -m pip install -r requirements-optional.txt
python scripts/compare_filterpy.py
```

The FilterPy script compares **known-map EKF localization** implemented natively and with FilterPy's EKF update. The known map is a simulator-truth map available *only* to this reference benchmark. This is **not** the same problem as unknown-map SLAM. We do **not** claim a full external SLAM comparison until an appropriate external SLAM package is installed and run on the same dataset.

## Work completed and where to find it

| Assignment | Source | Test / output |
| --- | --- | --- |
| 1: Agree coordinate frame definitions | `ubfalcons/frames.py` | `tests/test_frames_motion.py`, `results/01_coordinate_frames.png` |
| 2: Estimate stationary, straight and turning motion | `ubfalcons/motion.py` | motion tests, `results/02_trajectory_comparison.png` |
| 3: Avoid duplicate cones on repeated passes | `ubfalcons/mapping.py` | five-cone demo and colour-failure demo, figures 04 and 05 |
| 4: Measure position and heading errors | `ubfalcons/evaluate.py` | `results/03_position_and_heading_errors.png` and metrics JSON |
| Open challenge: noise, filtering, comparison | `ubfalcons/ekf_slam.py`, `ubfalcons/simulator.py`, `ubfalcons/known_map.py`, `ubfalcons/opencv_localization.py` | Figures 02 and 06; executed OpenCV comparison; optional FilterPy script |
| Recorded simulator-data adapter | `scripts/run_csv.py` | CSV schema below |

## Task 1 — Frame convention

**World frame:** right-handed 2D X/Y plane; X and Y in metres; yaw measured counter-clockwise from world +X in radians. **Car/body frame:** origin at vehicle reference point; +X points forward; +Y points left. **Sensor frame:** configurable 2D translation (forward, left) and counter-clockwise yaw relative to the car; this is a **planar teaching model**, not the full optical camera convention.

For `p_car` and car pose `(x, y, yaw)`:

```text
p_world = [x, y] + R(yaw) @ p_car
p_car   = R(yaw).T @ (p_world - [x, y])
R(yaw)  = [[cos(yaw), -sin(yaw)], [sin(yaw), cos(yaw)]]
```

Camera/sensor mounting composes body and sensor transforms. Tests cover 3m forward translation, 90° rotation, round trip, and sensor extrinsics. Agree these conventions with Perception; adapt their sensor optical or LiDAR frame via calibrated `tf` before feeding observations.

## Task 2 — Motion estimation

Dead reckoning integrates only **noisy measured** velocity `v` and yaw-rate `omega`, not truth. For one step `dt`, use the exact constant-turn-rate arc:

```text
omega ≠ 0: dx_body = v*sin(omega*dt)/omega
           dy_body = v*(1-cos(omega*dt))/omega
omega = 0: dx_body = v*dt; dy_body = 0
[x,y]_next = [x,y] + R(yaw) @ [dx_body,dy_body]
yaw_next = wrap(yaw + omega*dt)
```

Tests cover stationary, 2 m/s × 1 s = 2m, a 90° constant-radius arc, and a full-circle return. `results/02_trajectory_comparison.png` overlays truth, dead reckoning and filtered estimates. Truth is accessed only after predictions are generated.

## Task 3 — Cone data association

`ConeMap` transforms every `(range, bearing, color)` observation into world coordinates using an estimated pose; it checks nearest landmarks within a radius, requiring matching cone colour. It uses greedy nearest-first **one-to-one associations per scan**, prevents the same mapped cone from matching two observations in one scan, and updates positions by a running mean.

The reproducible five-cone example has **5 map entries after each of four passes** (`[5,5,5,5]`); each entry has four observations. A separate counterexample observes two different-colour cones only 0.16 m apart in separate scans: naïve distance-only association merges them into one entry, whereas colour-aware association retains two. This proves the simple nearest-only strategy can fail and provides a concrete reason for adding colour.

Caveat: on the full synthetic loop the **simple odometry-based mapper** produced 78 entries for 46 truth cones because pose drift and noise caused duplicate additions. This is an observed failure, not hidden. Joint EKF-SLAM in the base case estimated 46 cones. Aggressive noise increases its duplication too (see next section). Better gates, uncertainty-adaptive matching and global association are future work.

## Task 4 — Quantify error

At each timestamp:

```text
position_error(t) = sqrt((est_x-true_x)^2 + (est_y-true_y)^2)
heading_error(t)  = abs(wrap(est_yaw-true_yaw)) * 180/pi
position_RMSE     = sqrt(mean(position_error(t)^2))
```

All calculated `truth` comparisons happen in the `evaluate` module, not in state prediction or data association. The experiment also measures maximum error, final error, and mean heading error. Figures 02 and 03 present routes, position drift, and heading drift.

## Open challenge — actual code architecture

`EKFSLAM` is built **from scratch**: the state consists of car pose plus the 2D coordinates of every identified cone. It propagates the complete joint covariance with a Jacobian from the constant-turn-rate model; it uses range/bearing measurement innovations, colour-aware Mahalanobis gating, an augmented covariance when a new cone appears, and Joseph-form covariance updates.

Important assumptions: fixed, stationary cones; correct colour classification; initial world pose defined as (0,0,0); independent Gaussian measurement noise; a 2D kinematic car model; and time-synchronized measurements. New landmarks are not inserted using their ground-truth positions or identifiers. `cone_id_eval_only` is present in source data exclusively for later audit: estimators ignore that column. A regression test alters IDs, truth trajectories, and the truth cone map and verifies the SLAM estimate is unchanged.

### Measured outcomes on synthetic recordings

| Scenario | Dead-reckoning position RMSE | EKF-SLAM position RMSE | EKF mapped cones | True cones |
| --- | ---: | ---: | ---: | ---: |
| Baseline (seed 42) | 2.796 m | 0.152 m | 46 | 46 |
| Higher control + cone measurement noise (seed 43) | 5.955 m | 0.747 m | 110 | 46 |
| Low cone detection probability (seed 44) | 3.031 m | 0.598 m | 46 | 46 |

The results show strong correction on this deterministic stadium-shaped course under the assumed sensor model. They **do not establish vehicle-level accuracy**, and the higher-noise run demonstrates that loose association gates create serious map duplication (110 vs 46). The gate is 16.0 in squared Mahalanobis distance; it was selected on this synthetic exercise and must be calibrated against real false match/false negative tradeoffs.

**Additional optimistic reference:** native known-map EKF achieved 0.052 m RMSE with exact simulator cone coordinates, by design a different/easier problem. Off-the-shelf **OpenCV RANSAC geometric localization** with the pre-existing truth cone map achieved **0.194 m RMSE**, and all 150 update frames generated a valid geometric correction. OpenCV is a general computer-vision toolkit, not a full SLAM package, and the reference method benefits from knowing the physical cone map. An additional equivalent FilterPy-backed EKF can run with `scripts/compare_filterpy.py` after installing FilterPy, but FilterPy was unavailable in this build environment.

## Run on actual simulator measurements

Once Perception delivers timestamped **cone observations** and Vehicle State delivers **measured speed/yaw rate**, export two CSVs:

`odom.csv`:

```csv
step,v_mps,yaw_rate_rps,dt_s
1,2.0,0.0,0.1
2,2.0,0.15,0.1
```

`observations.csv`:

```csv
step,range_m,bearing_rad,color
1,5.5,0.18,blue
1,6.1,-0.22,yellow
2,5.3,0.14,blue
```

**Each `step` is a successive control/pose update starting at 1.** All observations at a `step` correspond to that update; leave missing scans absent. Range is in metres and bearing is in radians, relative to the **car origin** after applying any sensor mount transformation. Cone identity must **not** be inferred from simulator ground truth. Optional `truth.csv` for offline evaluation has one row for step 0 and each later step, with columns `step,x,y,yaw_rad`.

```bash
python scripts/run_csv.py \
  --odom data/base_odom.csv \
  --observations data/base_observations.csv \
  --truth data/base_truth.csv \
  --out results/recorded_estimates.csv
```

Remove `--truth` for a deployment-like replay. Replacing synthetic CSV paths with real recordings exercises the **same estimator code**. This does **not** ingest raw camera frames or point clouds; a perception detection/localization step is required to create measured `(range,bearing,color)` for each cone.

For **FSDS** the documented ROS bridge publishes `/fsds/testing_only/odom` and `/fsds/testing_only/track` as test ground truth only, plus sensor topics and sensor-frame transforms under `/tf_static`. The ground-truth topics are not available with competition mode enabled. **Never** feed test-only odometry or truth cone positions into the estimator; keep them for offline scoring. Source: https://fs-driverless.github.io/Formula-Student-Driverless-Simulator/v2.2.0/ros-bridge/

## Interpreting results and next engineering decisions

- On the noisy course, the EKF reduces position drift **but** creates 110 landmarks for 46 true cones. This is evidence of brittle data association, especially if colour readings are wrong or cone positions overlap.
- Before integration, agree the coordinate frames and transform chain with Perception (and confirm whether measurement `bearing` is from vehicle or mounted sensor).
- Tune measurement covariance and association thresholds from recorded residuals, not simulation tuning alone; reject known outliers and ensure one-to-one associations.
- Add realistic missed detections, colour misclassifications, wheel slip, time-offset and non-Gaussian errors, then evaluate across many random seeds.
- Validate on real FSDS logs, then on car data. The delivered OpenCV comparison is a first independent **known-map 2D localisation method**; separately benchmark a dedicated open-source full SLAM backend on unknown-map data before a competition-readiness claim. FilterPy provides an additional known-map EKF comparison when installed.

## Folder structure

```text
ubfalcons/       frames, motion, mapping, simulator, EKF-SLAM, evaluation, known-map reference
scripts/         run_all.py, run_csv.py, compare_filterpy.py
results/         generated figures, estimated routes/maps, summary_metrics.json
 data/           CSV inputs for baseline, high-noise, low-detection scenarios
 tests/          regression tests (15 pass, optional FilterPy test skips if not installed)
 docs/           submission report, technical explanations and integration guide
```

## Public references

- FSDS ROS Bridge and sensor-frame conventions: https://fs-driverless.github.io/Formula-Student-Driverless-Simulator/v2.2.0/ros-bridge/
- PythonRobotics EKF-SLAM learning reference (MIT): https://github.com/AtsushiSakai/PythonRobotics/tree/master/SLAM/EKFSLAM
- FilterPy open-source EKF library: https://github.com/rlabbe/filterpy
- OpenCV open-source toolkit / robust transform estimation: https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html

The project source code here is original teaching code; no third-party library code is reproduced. This implementation is a research/educational prototype and is not a safety-rated vehicle controller.
