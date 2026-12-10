"""Repeatable test scenarios for cone association (fixed random seeds).

Two kinds:

1. Focused scenarios on a 40 m straight with cone pairs every 5 m, each
   stressing one thing the brief asks for:
     repeated_sightings, close_together, noisy_positions,
     missed_detections, spurious_detections
2. Full-track scenarios: the Week 1 stadium track and its three noise
   settings (base, high_noise, dropout), mapped with three pose sources:
     truth  - perfect pose (upper bound for the mapper)
     ekf    - estimated pose from the estimator (+ its covariance)
     dr     - dead reckoning only (no correction, drifts)

Ground truth is only used to generate data and to score results.
"""
from dataclasses import dataclass, field
import os
import sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_WEEK1 = os.path.normpath(os.path.join(_HERE, "..", "..", "week1_baseline"))
if _WEEK1 not in sys.path:
    sys.path.insert(0, _WEEK1)

from ubfalcons.frames import world_to_local, cartesian_to_polar, wrap   # noqa: E402
from ubfalcons.motion import step as motion_step, jacobians                # noqa: E402
from ubfalcons.simulator import generate                                  # noqa: E402
from ubfalcons.ekf_slam import EKFSLAM                                    # noqa: E402

from .interfaces import PoseEstimate, ConeObservation                    # noqa: E402

FOV = np.deg2rad(95.0)
R_MIN, R_MAX = 0.8, 16.0


@dataclass
class Scenario:
    name: str
    description: str
    true_cones: dict                       # truth_id -> (x, y, colour)
    poses: dict                            # step -> PoseEstimate given to the mapper
    scans: dict                            # step -> [ConeObservation]
    range_std: float
    bearing_std: float
    true_path: np.ndarray = field(default=None)   # for plotting only
    pose_source: str = "truth"


# --------------------------------------------------------------------------
# focused scenarios
# --------------------------------------------------------------------------
def _straight_track(extra=()):
    cones = {}
    for k, x in enumerate(np.arange(3.0, 40.0, 5.0)):
        cones[f"b{k:02d}"] = (float(x), 2.25, "blue")
        cones[f"y{k:02d}"] = (float(x), -2.25, "yellow")
    for tid, x, y, col in extra:
        cones[tid] = (x, y, col)
    return cones


def _simulate(name, description, cones, seed, range_std=0.16, bearing_std=np.deg2rad(1.5),
              detect_prob=0.85, false_rate=0.0, pose_std=(0.05, 0.05, np.deg2rad(0.5)),
              speed=4.0, dt=0.2, length=40.0):
    rng = np.random.default_rng(seed)
    n = int(length / (speed * dt))
    truth = np.array([[speed * dt * k, 0.0, 0.0] for k in range(n + 1)])
    pose_cov = np.diag(np.square(pose_std))
    poses, scans = {}, {}
    for k in range(1, n + 1):
        noisy = truth[k] + rng.normal(0.0, pose_std)
        poses[k] = PoseEstimate(k, k * dt, float(noisy[0]), float(noisy[1]), float(wrap(noisy[2])), pose_cov)
        obs = []
        for tid, (x, y, col) in cones.items():
            r, b = cartesian_to_polar(world_to_local([x, y], truth[k]))
            if R_MIN <= r <= R_MAX and abs(b) <= FOV and rng.random() <= detect_prob:
                obs.append(ConeObservation(max(0.1, r + rng.normal(0, range_std)),
                                           float(wrap(b + rng.normal(0, bearing_std))), col, tid))
        for _ in range(rng.poisson(false_rate)):
            obs.append(ConeObservation(float(rng.uniform(2.0, 15.0)),
                                       float(rng.uniform(-np.deg2rad(60), np.deg2rad(60))),
                                       str(rng.choice(["blue", "yellow"])), None))
        rng.shuffle(obs)
        scans[k] = obs
    return Scenario(name, description, cones, poses, scans, range_std, bearing_std, truth[:, :2])


def focused_scenarios():
    close = _straight_track(extra=[
        ("b_pair_1m", 9.0, 2.25, "blue"),        # 1.0 m from b01 (x=8)
        ("b_pair_06m", 18.6, 2.25, "blue"),      # 0.6 m from b03 (x=18)
        ("y_by_blue", 28.0, 1.95, "yellow"),     # 0.3 m from b05 (x=28), other colour
    ])
    return [
        _simulate("repeated_sightings", "16 cones each seen ~20 times, normal noise", _straight_track(), 101),
        _simulate("close_together", "extra cones 1.0 m / 0.6 m (same colour) and 0.3 m (other colour) from a neighbour",
                  close, 102),
        _simulate("noisy_positions", "range noise 0.30 m, bearing 3 deg, pose noise 0.15 m / 2 deg",
                  _straight_track(), 103, range_std=0.30, bearing_std=np.deg2rad(3.0),
                  pose_std=(0.15, 0.15, np.deg2rad(2.0))),
        _simulate("missed_detections", "each visible cone detected only 40 % of the time",
                  _straight_track(), 104, detect_prob=0.40),
        _simulate("spurious_detections", "on average 1 false cone detection per scan",
                  _straight_track(), 105, false_rate=1.0),
    ]


# --------------------------------------------------------------------------
# full-track scenarios (Week 1 simulator)
# --------------------------------------------------------------------------
WEEK1_SETTINGS = {
    "base": dict(),
    "high_noise": dict(label="high_noise", seed=43, speed_noise=.25, turn_noise=.023, range_noise=.29,
                       bearing_noise=.05, speed_bias=.11, turn_bias=.014),
    "dropout": dict(label="dropout", seed=44, detect_prob=.38),
}
SENSOR_MODEL = {"base": (0.16, np.deg2rad(1.5)), "high_noise": (0.29, 0.05), "dropout": (0.16, np.deg2rad(1.5))}


def _scans_from_dataset(d):
    scans = {}
    for k, g in d["observations"].groupby("step"):
        scans[int(k)] = [ConeObservation(float(r.range_m), float(r.bearing_rad), r.color, r.cone_id_eval_only)
                         for r in g.itertuples(index=False)]
    return scans


def _truth_poses(d):
    t = d["truth"]
    cov = np.diag([1e-4, 1e-4, 1e-6])
    return {int(r.step): PoseEstimate(int(r.step), float(r.time_s), float(r.x), float(r.y), float(r.yaw_rad), cov)
            for r in t.itertuples(index=False)}


def _dr_poses(d, sigma_speed=.14, sigma_yaw_rate=.017):
    """Dead reckoning with its covariance grown by the same motion-noise model as the EKF."""
    x = np.zeros(3)
    P = np.diag([.03**2, .03**2, np.deg2rad(.5)**2])
    times = d["truth"].time_s.to_numpy()
    out = {0: PoseEstimate(0, 0.0, 0.0, 0.0, 0.0, P.copy())}
    for k, (v, w, dt) in enumerate(d["odom"][["v_mps", "yaw_rate_rps", "dt_s"]].to_numpy(), 1):
        F, G = jacobians(x, v, w, dt)
        x = motion_step(x, v, w, dt)
        P = F @ P @ F.T + G @ np.diag([sigma_speed**2, sigma_yaw_rate**2]) @ G.T
        out[k] = PoseEstimate(k, float(times[k]), float(x[0]), float(x[1]), float(x[2]), P.copy())
    return out


def ekf_poses(d):
    """Estimated pose from the team's Week 1 EKF (pose + pose covariance at every step).

    Stand-in for Fateen's Task 2 estimator until its output is available in the
    agreed CSV format (see interfaces.poses_from_dataframe).
    """
    est = EKFSLAM()
    times = d["truth"].time_s.to_numpy()
    obs = {int(k): list(v[["range_m", "bearing_rad", "color"]].itertuples(index=False, name=None))
           for k, v in d["observations"].groupby("step")}
    out = {0: PoseEstimate(0, 0.0, *est.x[:3], est.P[:3, :3].copy())}
    for k, (v, w, dt) in enumerate(d["odom"][["v_mps", "yaw_rate_rps", "dt_s"]].to_numpy(), 1):
        est.predict(v, w, dt)
        est.observe(obs.get(k, []))
        out[k] = PoseEstimate(k, float(times[k]), float(est.x[0]), float(est.x[1]), float(est.x[2]),
                              est.P[:3, :3].copy())
    return out


def full_track_scenario(setting="base", pose_source="ekf", dataset=None, poses=None):
    d = dataset if dataset is not None else generate(**WEEK1_SETTINGS[setting])
    if poses is None:
        poses = {"truth": _truth_poses, "ekf": ekf_poses, "dr": _dr_poses}[pose_source](d)
    cones = {r.cone_id: (float(r.x), float(r.y), r.color) for r in d["cones"].itertuples(index=False)}
    rs, bs = SENSOR_MODEL[setting]
    return Scenario(f"track_{setting}_{pose_source}", f"Week 1 track, {setting} noise, {pose_source} pose",
                    cones, poses, _scans_from_dataset(d), rs, bs,
                    d["truth"][["x", "y"]].to_numpy(), pose_source)


def run(scenario, config):
    """Run one mapper configuration over a scenario; returns the mapper."""
    from .cone_map import ConeMapper
    from dataclasses import replace
    cfg = replace(config, range_std=scenario.range_std, bearing_std=scenario.bearing_std)
    m = ConeMapper(cfg)
    for k in sorted(scenario.scans):
        if k in scenario.poses:
            m.update(scenario.poses[k], scenario.scans[k])
    return m
