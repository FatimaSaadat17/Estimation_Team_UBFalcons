# Week 3 · Zayd · ROS 2 map publishing

Publishes the Group 02 cone map on `/estimation/cone_map` and checks that a subscriber can receive and use it.

## Status

| Item | Status |
| --- | --- |
| Map conversion, replay and checking logic | Tested without ROS 2, also against Platform's `falcons_msgs` files and `messages.py` validator |
| Message format | **Official team format** since 19 December: `falcons_msgs/ConeMap` from [UBFalcons/apc-autonomy](https://github.com/UBFalcons/apc-autonomy) (branch `platform/ros2-loop`, still marked PROPOSED there until issue #18 is signed off) |
| Build, publishing and receiving in ROS 2 Humble | The earlier provisional format passed on 13 December in the `ros:humble` container for the `base`, `high_noise`, `two_laps` and `dropout` runs. **The official-format version still needs this rerun** (command below) |
| Planning's own code receiving the map | **Not done.** Only a stand-in exists |

The input is a recorded synthetic run, replayed at real speed. It is not live sensor data.

## Official format (what Planning receives)

| | Official (`falcons_msgs`) | Used here until 19 Dec (`cone_map_msgs`, removed) |
| --- | --- | --- |
| Message | `ConeMap {header, MapCone[] cones}` | `ConeMap {header, seq, Cone[] cones}` |
| Each cone | `id, x, y, colour, times_seen` | `id, position, colour, covariance, n_observations, last_seen_step` |
| Rate | 10 Hz | once per scan with cones (about 5 Hz) |
| Time-out | 0.4 s (an older map counts as missing) | 0.5 s |
| QoS | reliable, keep last 5, volatile | reliable, keep last 1, transient local |

- `times_seen` is the mapper's `n_observations` (sightings fused into the cone).
- `seq`, covariance and `last_seen_step` have no official field. They are still in the JSON maps.
- `header.stamp` is the time of the newest pose the mapper has processed. The car has a pose every 0.2 s. When a pose has no cones in view, the map stays the same but still gets that pose's time, meaning "current as of this time, nothing new seen". Without this, a 0.4 s gap in the `dropout` run would make Planning treat the map as missing. Note that the [Week 2 contract](../../week-02/zayd/map_contract.md) proposed the time of the last *update* instead, so the team should confirm this choice.
- The publisher sends the newest map every 0.1 s, so each map goes out about twice. It never stamps a map with the sending time, only with its pose time.

## What is here

| Path | Purpose |
| --- | --- |
| [publisher.py](ros2/cone_map_ros/cone_map_ros/publisher.py) | Runs Moazzam's mapper on a recorded run and publishes the newest map at 10 Hz |
| [planning_stand_in.py](ros2/cone_map_ros/cone_map_ros/planning_stand_in.py) | Receives the map, checks it and pairs blue and yellow cones into gates |
| [core.py](ros2/cone_map_ros/cone_map_ros/core.py) | The logic behind both, with no ROS 2 code, including the official-format check |
| [run_test.sh](ros2/run_test.sh) | Repeatable test: build, publish, receive, PASS or FAIL |

## Run the checks without ROS 2

From the repository root, with the [team dependencies](../../../README.md) installed:

```sh
python -m pytest -q weeks/week-03/zayd
```

Two of the checks compare against Platform's files. To include them, point `APC_REPO` at a clone of apc-autonomy with `platform/ros2-loop` checked out:

```sh
APC_REPO=/path/to/apc-autonomy python -m pytest -q weeks/week-03/zayd
```

## Run the ROS 2 test

The official messages are built from apc-autonomy, so both repositories are needed. With Docker, from this repository's root in Linux, macOS or WSL:

```sh
docker run --rm -v "$PWD:/repo" -v /path/to/apc-autonomy:/apc -e APC_REPO=/apc ros:humble bash -c \
  "apt-get update && apt-get install -y python3-pandas python3-scipy && bash /repo/weeks/week-03/zayd/ros2/run_test.sh"
```

On a machine that already has ROS 2 Humble, `python3-pandas` and `python3-scipy`:

```sh
APC_REPO=/path/to/apc-autonomy bash weeks/week-03/zayd/ros2/run_test.sh
```

It takes about 30 seconds after the build and should print a line starting with `PASS`. Add `high_noise`, `two_laps` or `dropout` after `run_test.sh` to test another run.

The test fails if:

- a map breaks the official format (frame, unique ids, colour names, `times_seen` of at least 1)
- a map is more than 0.4 s old on arrival, or there is a longer gap than that between maps
- a map's stamp goes backwards
- the final map differs from the one that was published
- no blue and yellow cones can be paired

## Launch the demo

After `run_test.sh` has built the packages once, in a shell with ROS 2 Humble:

```sh
source /tmp/cone_map_ws/install/setup.bash
ros2 launch cone_map_ros demo.launch.py repo:=/path/to/Estimation_Team_UBFalcons
```

## Connect Planning

1. Use `falcons_msgs` from apc-autonomy. It is the same package Planning already builds.
2. Subscribe to `/estimation/cone_map` with the team QoS (reliable, keep last 5), as `MAP_QOS` in [publisher.py](ros2/cone_map_ros/cone_map_ros/publisher.py).
3. Replace the stored map with each new message. Treat a map older than 0.4 s as missing. Ids are not consecutive and one can disappear when two cones merge. See the [contract](../../week-02/zayd/map_contract.md).
4. Run the publisher, then record Planning's output as the evidence for this task.

## Known limits

- The publisher replays recorded poses and detections. Live use needs it connected to Fateen's estimator and Perception's detections.
- After the last recorded pose the publisher stops, so a subscriber that is still running sees the map go stale, as it would if Estimation stopped.
- Moved to the official format by Moazzam on 19 December; the original publisher and stand-in are Zayd's work.

[Team overview](../../../README.md)
