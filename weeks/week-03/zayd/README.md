# Week 3 · Zayd · ROS 2 map publishing

Publishes the Group 02 cone map on `/estimation/cone_map` and checks that a subscriber can receive and use it.

## Status

| Item | Status |
| --- | --- |
| Map conversion, replay and checking logic | Tested without ROS 2 |
| Build, publishing and receiving in ROS 2 Humble | Passed on 13 December in the `ros:humble` container, for the `base`, `high_noise`, `two_laps` and `dropout` runs |
| `demo.launch.py` | Passed in the same container |
| Message format | **Provisional.** Platform and Planning have not agreed it |
| Planning's own code receiving the map | **Not done.** Only a stand-in exists |

The input is a recorded synthetic run, replayed at real speed. It is not live sensor data.

## What is here

| Path | Purpose |
| --- | --- |
| [ros2/cone_map_msgs](ros2/cone_map_msgs/) | Provisional `ConeMap` and `Cone` messages |
| [publisher.py](ros2/cone_map_ros/cone_map_ros/publisher.py) | Runs Moazzam's mapper on a recorded run and publishes the map after each scan |
| [planning_stand_in.py](ros2/cone_map_ros/cone_map_ros/planning_stand_in.py) | Receives the map, checks it and pairs blue and yellow cones into gates |
| [core.py](ros2/cone_map_ros/cone_map_ros/core.py) | The logic behind both, with no ROS 2 code |
| [run_test.sh](ros2/run_test.sh) | Repeatable test: build, publish, receive, PASS or FAIL |

## Run the checks without ROS 2

From the repository root, with the [team dependencies](../../../README.md) installed:

```sh
python -m pytest -q weeks/week-03/zayd
```

## Run the ROS 2 test

With Docker, from the repository root in Linux, macOS or WSL:

```sh
docker run --rm -v "$PWD:/repo" ros:humble bash -c \
  "apt-get update && apt-get install -y python3-pandas python3-scipy && bash /repo/weeks/week-03/zayd/ros2/run_test.sh"
```

On a machine that already has ROS 2 Humble, `python3-pandas` and `python3-scipy`:

```sh
bash weeks/week-03/zayd/ros2/run_test.sh
```

It takes about 30 seconds after the build and should print a line starting with `PASS`. Add `high_noise`, `two_laps` or `dropout` after `run_test.sh` to test another run.

The test fails if:

- a map breaks the [Week 2 contract](../../week-02/zayd/map_contract.md)
- a map is more than 0.5 s old on arrival, or there is a longer gap than that between maps
- the final map differs from the one that was published
- no blue and yellow cones can be paired

## Launch the demo

After `run_test.sh` has built the packages once, in a shell with ROS 2 Humble:

```sh
source /tmp/cone_map_ws/install/setup.bash
ros2 launch cone_map_ros demo.launch.py repo:=/path/to/Estimation_Team_UBFalcons
```

## Connect Planning

1. Build `cone_map_msgs` in Planning's workspace.
2. Subscribe to `/estimation/cone_map` with the same settings as `MAP_QOS` in [publisher.py](ros2/cone_map_ros/cone_map_ros/publisher.py).
3. Replace the stored map with each new message. See the subscriber rules in the [contract](../../week-02/zayd/map_contract.md).
4. Run the publisher, then record Planning's output as the evidence for this task.

## Known limits

- The publisher replays recorded poses and detections. Live use needs it connected to Fateen's estimator and Perception's detections.
- It publishes only when a scan contains cones. In the `dropout` run the longest gap is 0.4 s, close to the 0.5 s limit.
- `stamp` and `seq` follow the proposed contract here. The JSON exporter still needs the fixes listed there.

[Team overview](../../../README.md)
