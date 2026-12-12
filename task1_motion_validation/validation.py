"""Generate, replay and score the Task 1 motion recordings."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

# The Week 1 baseline is a sibling project with its own import root.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "week1_baseline"))

from ubfalcons.ekf_slam import EKFSLAM
from ubfalcons.evaluate import metrics
from ubfalcons.frames import cartesian_to_polar, world_to_local, wrap
from ubfalcons.motion import integrate


CONFIG = json.loads((HERE / "scenarios.json").read_text())
CONTROL_COLUMNS = ["v_mps", "yaw_rate_rps", "dt_s"]
POSE_COLUMNS = ["x", "y", "yaw"]


def cases():
    for scenario in CONFIG["motion"]:
        for seed in CONFIG["seeds"]:
            yield scenario, seed, f"{scenario}_{seed}"


def cone_layout(scenario, radius):
    """Fixed synthetic landmarks in the map frame, used by the simulator only."""
    if scenario == "turning":
        # Place cones around the outside of the small Week 1 turning circle.
        angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        return [(np.array([0, radius]) + 3.5 * np.array([np.cos(a), np.sin(a)]),
                 "blue" if i % 2 == 0 else "yellow") for i, a in enumerate(angles)]
    return [([x, y], color) for x in range(3, 20, 4)
            for y, color in ((2.25, "blue"), (-2.25, "yellow"))]


def simulate(scenario, seed):
    """Return noisy odometry, cone detections, and a separate truth table."""
    motion = CONFIG["motion"][scenario]
    speed, yaw_rate = motion["speed_mps"], motion["yaw_rate_rps"]
    noise = CONFIG["odometry"]
    sensor = CONFIG["cone_sensor"]
    dt = CONFIG["dt_s"]
    steps = np.arange(CONFIG["steps"] + 1)
    time = steps * dt
    angle = yaw_rate * time
    radius = speed / yaw_rate if yaw_rate else 0.0
    if yaw_rate:
        xy = np.column_stack((radius * np.sin(angle), radius * (1 - np.cos(angle))))
    else:
        xy = np.column_stack((speed * time, np.zeros_like(time)))
    truth = pd.DataFrame(dict(step=steps, t=time, x=xy[:, 0], y=xy[:, 1], yaw=wrap(angle)))

    odom_seed, cone_seed = np.random.SeedSequence(seed).spawn(2)
    odom_rng = np.random.default_rng(odom_seed)
    cone_rng = np.random.default_rng(cone_seed)
    n = len(steps) - 1
    measured_speed = speed + odom_rng.normal(noise["speed_bias_mps"], noise["speed_std_mps"], n)
    measured_yaw_rate = yaw_rate + odom_rng.normal(noise["yaw_rate_bias_rps"], noise["yaw_rate_std_rps"], n)
    odom = pd.DataFrame(dict(step=steps[1:], time_s=time[1:], v_mps=measured_speed,
                             yaw_rate_rps=measured_yaw_rate, dt_s=dt))

    cones = cone_layout(scenario, radius)
    half_fov = np.deg2rad(sensor["half_fov_deg"])
    bearing_std = np.deg2rad(sensor["bearing_std_deg"])
    rows = []
    for row in truth.iloc[1:].itertuples(index=False):
        pose = (row.x, row.y, row.yaw)
        for point, color in cones:
            distance, bearing = cartesian_to_polar(world_to_local(point, pose))
            if not sensor["min_range_m"] <= distance <= sensor["max_range_m"] or abs(bearing) > half_fov:
                continue
            if cone_rng.random() >= sensor["detection_probability"]:
                continue
            measured_range = max(0.1, distance + cone_rng.normal(0.0, sensor["range_std_m"]))
            measured_bearing = float(wrap(bearing + cone_rng.normal(0.0, bearing_std)))
            rows.append((row.step, row.t, measured_range, measured_bearing, color))
    observations = pd.DataFrame(rows, columns=["step", "time_s", "range_m", "bearing_rad", "color"])
    return odom, observations, truth


def generate(data_dir):
    for scenario, seed, case in cases():
        directory = data_dir / case
        directory.mkdir(parents=True, exist_ok=True)
        for name, table in zip(("odom", "observations", "truth"), simulate(scenario, seed)):
            table.to_csv(directory / f"{name}.csv", index=False)


def pose_table(odom, poses):
    return pd.DataFrame(dict(step=np.r_[0, odom["step"]], t=np.r_[0.0, odom["time_s"]],
                             x=poses[:, 0], y=poses[:, 1], yaw=poses[:, 2]))


def ekf_reference(odom, observations):
    """Replay the Week 1 EKF-SLAM using only noisy controls and cone scans."""
    noise = CONFIG["odometry"]
    sensor = CONFIG["cone_sensor"]
    ekf = EKFSLAM(sigma_speed=noise["speed_std_mps"], sigma_yaw_rate=noise["yaw_rate_std_rps"],
                  sigma_range=sensor["range_std_m"], sigma_bearing=np.deg2rad(sensor["bearing_std_deg"]))
    scans = {step: list(scan[["range_m", "bearing_rad", "color"]].itertuples(index=False, name=None))
             for step, scan in observations.groupby("step")}
    poses = [ekf.x[:3].copy()]
    for row in odom.itertuples(index=False):
        ekf.predict(row.v_mps, row.yaw_rate_rps, row.dt_s)
        ekf.observe(scans.get(row.step, []))
        poses.append(ekf.x[:3].copy())
    return pose_table(odom, np.asarray(poses))


def write_reference(data_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for _, _, case in cases():
        odom = pd.read_csv(data_dir / case / "odom.csv")
        observations = pd.read_csv(data_dir / case / "observations.csv")
        ekf_reference(odom, observations).to_csv(out_dir / f"{case}.csv", index=False)


def read_aligned_poses(path, expected):
    """Require one finite pose at every recorded step, including the origin time."""
    table = pd.read_csv(path)
    columns = ["step", "t", *POSE_COLUMNS]
    missing = set(columns) - set(table.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
    try:
        values = table[columns].to_numpy(dtype=float)
    except ValueError as error:
        raise ValueError(f"{path}: pose columns must be numeric") from error
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: pose columns must be finite")
    if not np.array_equal(values[:, 0], expected["step"]):
        raise ValueError(f"{path}: expected exactly one pose per odometry step, starting at step 0")
    if not np.allclose(values[:, 1], expected["t"], atol=1e-6, rtol=0.0):
        raise ValueError(f"{path}: timestamps must match the odometry times within 1 microsecond")
    return values[:, 2:]


def score(data_dir, ekf_dir=None):
    """Compare estimates only after replay, using truth kept in a separate file."""
    rows, traces = [], []
    for scenario, seed, case in cases():
        odom = pd.read_csv(data_dir / case / "odom.csv")
        dead_reckoning = integrate(odom[CONTROL_COLUMNS].to_numpy())
        expected = pose_table(odom, dead_reckoning)
        estimates = {"dead_reckoning": dead_reckoning}
        if ekf_dir is not None:
            estimates["ekf"] = read_aligned_poses(ekf_dir / f"{case}.csv", expected)
        truth = read_aligned_poses(data_dir / case / "truth.csv", expected)
        for method, estimate in estimates.items():
            rows.append(dict(scenario=scenario, seed=seed, method=method, **metrics(estimate, truth)))
            traces.append(pd.DataFrame(dict(
                scenario=scenario, seed=seed, method=method, t=expected["t"],
                position_error_m=np.linalg.norm(estimate[:, :2] - truth[:, :2], axis=1),
                heading_error_deg=np.abs(np.rad2deg(wrap(estimate[:, 2] - truth[:, 2]))),
            )))
    return pd.DataFrame(rows), pd.concat(traces, ignore_index=True)
