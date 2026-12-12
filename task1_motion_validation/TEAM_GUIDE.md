# Fatima’s Task 1 · Team guide

We wanted to answer one question. How far does the car’s estimated position and heading drift when its speed and turning-rate readings are noisy, and how much can cone detections help?

## 1. Make three repeatable test drives

Each simulated drive lasts eight seconds. The car either drives straight for 16 metres, makes two left circles, or stays still. We add small random errors and a constant bias to the speed and turning-rate readings. We run each motion ten times with fixed random seeds, so everyone can regenerate the same 30 recordings. [Noise settings](scenarios.json)

| File in each recording | What it contains |
| --- | --- |
| `odom.csv` | Noisy speed and turning-rate readings |
| `observations.csv` | Simulated cone detections with distance, direction, and colour |
| `truth.csv` | The simulator’s actual position and heading, reserved for scoring |

## 2. Estimate the car’s motion two ways

1. **Dead reckoning** starts at the origin and adds up the movement implied by the speed and turning-rate readings. Small errors accumulate. In the stationary test, it can estimate movement even while the simulated car stays still.
2. **The Week 1 EKF-SLAM reference** starts with the same readings. It predicts the car’s movement, then uses repeated sightings of cones to adjust that prediction. With empty cone scans, its estimated path matches dead reckoning.

## 3. Compare both estimates with the simulator

Position RMSE measures how far the estimated position is from the actual position throughout the run, giving larger misses more weight. Mean heading error measures how far off the car’s direction is on average. Lower is better for both.

| Motion | Position RMSE, dead reckoning → reference | Mean heading error, dead reckoning → reference |
| --- | ---: | ---: |
| Straight | 0.419 m → 0.092 m | 1.81° → 0.77° |
| Turning | 0.103 m → 0.066 m | 1.81° → 1.01° |
| Stationary | 0.351 m → 0.057 m | 1.81° → 0.58° |

Both metrics improved in all 30 synthetic runs. Turning saw the smallest position improvement, and some points along the turn still had higher error with the filter. In the chart, the top row shows position error and the bottom row shows heading error. Each line averages ten runs. [Per-run numbers](results/metrics_by_seed.csv)

![Position and heading error for dead reckoning and the Week 1 reference across the three motions](results/comparison.png)

## 4. Rerun the comparison

Run these commands from the repository root. The last command puts the regenerated figures and CSVs in `task1_motion_validation/data/team_review/`.

```bash
python -m pip install -r week1_baseline/requirements.txt
python task1_motion_validation/run_task1.py generate
python task1_motion_validation/run_task1.py reference
python task1_motion_validation/run_task1.py evaluate \
  --ekf-dir task1_motion_validation/data/reference \
  --ekf-label 'Week 1 EKF-SLAM' \
  --out task1_motion_validation/data/team_review
```

## 5. Run the same test with Fateen’s filter

The sprint comparison is pending Fateen’s Task 2 results. The handoff is to replay the same recordings and export one CSV per run, such as `straight_42.csv`, with `step,t,x,y,yaw` aligned to the original timestamps. The scoring script can then produce the same figures and metrics for his filter. [Pose format and evaluation command](README.md#handoff-to-fateen)
