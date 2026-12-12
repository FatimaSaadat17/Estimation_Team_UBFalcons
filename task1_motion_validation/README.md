# Task 1 · Noisy motion baseline and validation

**UB Falcons Estimation & Mapping · Fatima · Weeks 2–3**

[Step-by-step guide for the team](TEAM_GUIDE.md)

## Sprint review

Across 30 paired synthetic runs, the Week 1 EKF-SLAM reference lowered position RMSE, final position error, and mean absolute heading error on every run. It replayed the same noisy speed and yaw-rate readings as dead reckoning and used simulated cone range and bearing for measurement updates. Fateen’s Task 2 comparison is pending his pose exports for these recordings.

| Motion | Position RMSE, DR → EKF (m) | Final position error, DR → EKF (m) | Heading MAE, DR → EKF (°) |
| --- | ---: | ---: | ---: |
| Straight | 0.419 → 0.092 | 0.814 → 0.158 | 1.807 → 0.771 |
| Turning | 0.103 → 0.066 | 0.153 → 0.083 | 1.807 → 1.007 |
| Stationary | 0.351 → 0.057 | 0.626 → 0.064 | 1.807 → 0.576 |

Each cell averages the per-run metric over seeds 42–51. Position error is the Euclidean distance to the simulated pose. Heading error is the absolute wrapped yaw difference in degrees. The traces average the instantaneous errors across seeds at each timestamp. [Baseline plot](results/baseline.png) · [Comparison plot](results/comparison.png) · [Per-seed metrics](results/metrics_by_seed.csv) · [Summary and paired wins](results/summary.csv)

The turning runs had the smallest position-RMSE gain. Some individual estimates worsened even when the run improved overall. At 3.2 s in turning seed 42, position error rose from 0.016 m with dead reckoning to 0.104 m with the reference. With empty cone scans, the reference reproduces the dead-reckoning pose, as checked by the prediction-only test. These results describe the synthetic noise and sightlines below. The stationary case also has repeated views of fixed cones, which give the reference a way to correct drift.

## Scenarios and noise

All three scenarios start at the map origin with heading zero and run for 8 s at 10 Hz. They extend the commands from the Week 1 motion tests. Straight drives at 2 m/s and covers 16 m. Turning holds 2 m/s and π/2 rad/s and completes two left circles. Stationary commands zero speed and yaw rate. The closed-form line and circle define the simulated ground truth.

| Simulated reading | Additive bias | Gaussian standard deviation |
| --- | ---: | ---: |
| Speed | +0.075 m/s | 0.13 m/s |
| Yaw rate | +0.008 rad/s | 0.012 rad/s |
| Cone range | 0 m | 0.16 m |
| Cone bearing | 0° | 1.5° |

The noise values follow the Week 1 simulator’s base settings. Noise draws are independent across samples and channels. Speed is signed and receives the same bias and noise while stationary. Each seed repeats the same odometry perturbations across the three motions, so their dead-reckoning heading errors are identical. Cone detections use a separate random stream, an 85% detection probability for visible cones, a 0.8–16 m range and a ±95° field of view. Straight and stationary use fixed cones at the sides of a lane. Turning uses cones around the circle. Generated detections contain range, bearing and colour. [Scenario configuration](scenarios.json)

## Reproduce the evidence

Run from the repository root. The Task 1 scripts reuse the Week 1 dependencies, motion model, scoring metrics and EKF-SLAM implementation.

```bash
python -m pip install -r week1_baseline/requirements.txt
python task1_motion_validation/run_task1.py generate
python task1_motion_validation/run_task1.py reference
python task1_motion_validation/run_task1.py evaluate \
  --ekf-dir task1_motion_validation/data/reference --ekf-label 'Week 1 EKF-SLAM'
python -m pytest -q task1_motion_validation/tests
```

The recordings are generated under `task1_motion_validation/data/`. Every `<motion>_<seed>/` has `odom.csv` and `observations.csv` for the estimator, and `truth.csv` for offline scoring. `evaluate` by itself scores dead reckoning. Use `--out` to keep a new comparison in its own directory. A global `--data-dir PATH` before the subcommand reads or writes a separate copy of the recordings.

## Handoff to Fateen

Use each generated `odom.csv` with `step,time_s,v_mps,yaw_rate_rps,dt_s`. For a cone-based measurement update, use that run’s `observations.csv` with `step,time_s,range_m,bearing_rad,color`. The first control interval ends at step 1. Give the estimator the known initial pose `(0, 0, 0)` and keep `truth.csv` for evaluation. The Week 1 reference uses the configured noise standard deviations in its covariance model and integrates the readings with their biases intact.

Write one pose CSV per run, named `<motion>_<seed>.csv`, with `step,t,x,y,yaw` starting at step 0 and continuing through the last odometry step. Align every row to the recorded step and elapsed time in seconds. Positions are in metres in `map`, with +X initially forward and +Y left. Yaw is counter-clockwise in radians. Cone bearings use `base_link`. The column names match Task 3’s pose handoff, and additional covariance columns are accepted. [Task 3 pose interface](../task3_cone_association/docs/pose_interface.md)

```bash
python task1_motion_validation/run_task1.py evaluate \
  --ekf-dir /path/to/task2_poses --ekf-label 'Fateen Task 2 EKF' \
  --out /path/to/task2_comparison
```
