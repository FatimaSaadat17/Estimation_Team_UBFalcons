# Pose hand-over: Task 2 (Fateen) → Task 3 (Moazzam)

**Status:** proposal from the mapping side, to agree with Fateen.

## What the mapper needs from the estimator
One row per time step, as CSV (offline) or the matching ROS 2 message (online):

| Column | Unit | Required | Meaning |
|---|---|---|---|
| `step` | – | yes | Step number. Must match the `step` of the cone detections from the same moment |
| `t` | s | yes | Time since start |
| `x`, `y` | m | yes | Car position in the `map` frame |
| `yaw` | rad | yes | Heading, counter-clockwise from map +X, wrapped to [-π, π) |
| `cov_xx`, `cov_xy`, `cov_xyaw`, `cov_yy`, `cov_yyaw`, `cov_yawyaw` | m², m·rad, rad² | **strongly recommended** | Upper triangle of the 3×3 pose covariance |

If the covariance columns are missing, the mapper assumes 5 cm and 1° (`DEFAULT_POSE_COV`). That is only reasonable for a good, corrected pose.

Example file: `results/example_estimator_poses_base.csv` (written by `scripts/run_task3.py`).
Loader: `cone_mapping.interfaces.poses_from_dataframe`.

Online (ROS 2), the natural equivalent is `geometry_msgs/PoseWithCovarianceStamped` in frame `map`. Its 6×6 covariance carries the x, y and yaw terms above.

## Why the covariance matters
Method C uses the pose uncertainty to decide how far a sighting may be from a known cone and still count as "the same cone". Leave it out, or make it too small, and drifted sightings become **duplicates**. Make it too big and nearby cones can get **merged**.

## The most important finding for Task 2
The same mapper (method C) was fed three different poses on the Week 1 track (`results/fig08_pose_source_effect.png`):

| Pose given to the mapper | Base noise: map cones (46 real) | Map position error |
|---|---|---|
| Perfect (simulator truth) | 46 | 0.08 m |
| Estimated, **corrected by cone observations** (Week 1 EKF-SLAM) | 46 | 0.16 m |
| Dead reckoning only (speed + yaw rate, no correction) | 54 (8 duplicates) | 2.80 m |

**If the Task 2 EKF only uses speed and yaw rate (and IMU), with no observation update, its pose will drift like dead reckoning, and the map will drift with it.** Association can't fix that; it can only stop the drift from creating duplicates. For a usable map, the pose has to be corrected by something that doesn't drift, such as cone observations (SLAM) or an absolute reference. This matches the brief's note: don't claim drift correction without observations that correct drift.

## Until Fateen's output is available
`cone_mapping.scenarios.ekf_poses` uses the team's Week 1 EKF-SLAM as a stand-in, and exports its pose and covariance in exactly this format. Swapping in Fateen's estimator means producing the same CSV and running:

```bash
python scripts/map_from_csv.py --poses <fateen_poses.csv> --observations <detections.csv> --out results/map.json
```
