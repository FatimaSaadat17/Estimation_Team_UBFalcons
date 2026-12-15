#!/bin/bash
# Build the packages, publish a recorded run over ROS 2 and check what arrives.
# Exits with 0 only if the Planning stand-in reports PASS.
#   bash weeks/week-03/zayd/ros2/run_test.sh [run]      (run: base, high_noise, two_laps or dropout)
set -eo pipefail
RUN="${1:-base}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
WS="${CONE_MAP_WS:-/tmp/cone_map_ws}"      # build output stays out of the repository

source "/opt/ros/${ROS_DISTRO:-humble}/setup.bash"
mkdir -p "$WS" && cd "$WS"
colcon build --base-paths "$HERE"
source install/setup.bash

# Started directly, not with "ros2 run", so that the kill below really stops it.
"$WS/install/cone_map_ros/lib/cone_map_ros/publisher" --ros-args \
  -p repo:="$REPO" -p run:="$RUN" -p wait_for_subscriber:=true &
PUBLISHER=$!
trap 'kill $PUBLISHER 2>/dev/null || true' EXIT
ros2 run cone_map_ros planning_stand_in --ros-args -p repo:="$REPO" -p run:="$RUN"
