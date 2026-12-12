# Task 2 · Fateen · EKF and estimator integration

[Technical report](../weeks/week-03/fateen/Task2-validation.pdf) · [Configuration](config.json) · [Pose estimator](estimator.py) · [Test log](results/tests.log)

## Reproduce from the repository root

Install the dependencies in the [team instructions](../README.md). These commands regenerate synthetic inputs and results. Use a clean working tree to keep any local experiments separate.

```sh
export PYTHONPATH="$PWD/week1_baseline:$PWD/task3_cone_association:$PWD/task2"
sh task2/run_paired.sh
python task2/validate.py
python task2/repeat.py
python -m pytest -q
```

## Fatima · 10 Hz

[30 pose files](results/fatima/poses/) use steps 0–80 and seeds 42–51. The filter reads only odometry and cone scans. The evaluator uses truth for scoring. [Per-seed results](results/fatima/comparison/metrics_by_seed.csv) include two regressions versus dead reckoning. Turning seed 44 increased position RMSE and turning seed 43 increased endpoint error. Use the task1 profile for these recordings.

## Moazzam · 5 Hz

Use one directory for each matched pair. Run after setting PYTHONPATH above.

```sh
D=task2/results/two_laps
python task2/estimator.py --odom "$D/odom.csv" --observations "$D/detections.csv" --out replay.csv
python task3_cone_association/scripts/map_from_csv.py --poses replay.csv --observations "$D/detections.csv" --out replay_map.json
```

The two-lap sample contains 301 poses and 1,892 detections. Use results/base for seed 42 alone. For high_noise use --profile high_noise on the estimator and --range-std 0.29 --bearing-std-deg 2.86478897565 on the mapper. In maps.csv, ekf denotes Week 1 and task2 denotes this estimator.

## Zayd · Planning

[Example map](results/two_laps/map.json) and [pose adapter](ros_pose.py) use the map frame. Keep the matching detection timestamp. The adapter fills x, y and yaw covariance at indices 0, 1 and 5. Only the message fields were tested offline. Confirm unused axes, topic and QoS with Platform before live testing.
