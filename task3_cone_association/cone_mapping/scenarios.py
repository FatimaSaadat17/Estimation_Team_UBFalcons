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
# A "scenario" is everything the mapper needs for one run (a pose and a list of
# cone detections for every time step), plus the true cone positions used to
# score the result afterwards. Every scenario uses a fixed random seed, so the
# same "random" noise is produced every time and results are exactly repeatable.
from dataclasses import dataclass, field
import os
import sys
import numpy as np

# Make the team's Week 1 code (../../week1_baseline/ubfalcons) importable,
# so we can reuse its frames, motion model, simulator and EKF.
_HERE = os.path.dirname(os.path.abspath(__file__))
_WEEK1 = os.path.normpath(os.path.join(_HERE, "..", "..", "week1_baseline"))
if _WEEK1 not in sys.path:
    sys.path.insert(0, _WEEK1)

from ubfalcons.frames import world_to_local, cartesian_to_polar, wrap   # noqa: E402
from ubfalcons.motion import step as motion_step, jacobians                # noqa: E402
from ubfalcons.simulator import generate                                  # noqa: E402
from ubfalcons.ekf_slam import EKFSLAM                                    # noqa: E402

from .interfaces import PoseEstimate, ConeObservation                    # noqa: E402

# Pretend sensor: sees cones within 95 degrees either side of straight ahead,
# between 0.8 m and 16 m away (the same limits as the Week 1 simulator).
FOV = np.deg2rad(95.0)
R_MIN, R_MAX = 0.8, 16.0


@dataclass
class Scenario:
    """One complete test case: input data for the mapper + the truth for scoring."""
    name: str
    description: str
    true_cones: dict                       # truth_id -> (x, y, colour)
    poses: dict                            # step -> PoseEstimate given to the mapper
    scans: dict                            # step -> [ConeObservation]
    range_std: float                       # sensor noise this scenario was made with
    bearing_std: float
    true_path: np.ndarray = field(default=None)   # for plotting only
    pose_source: str = "truth"


# --------------------------------------------------------------------------
# focused scenarios
# --------------------------------------------------------------------------
def _straight_track(extra=()):
    """16 cones: a blue/yellow pair every 5 m from x = 3 m to 38 m, 4.5 m apart.

    'extra' adds more cones as (id, x, y, colour), used by the close-together test.
    """
    cones = {}
    for k, x in enumerate(np.arange(3.0, 40.0, 5.0)):
        cones[f"b{k:02d}"] = (float(x), 2.25, "blue")     # left side
        cones[f"y{k:02d}"] = (float(x), -2.25, "yellow")  # right side
    for tid, x, y, col in extra:
        cones[tid] = (x, y, col)
    return cones


def _simulate(name, description, cones, seed, range_std=0.16, bearing_std=np.deg2rad(1.5),
              detect_prob=0.85, false_rate=0.0, pose_std=(0.05, 0.05, np.deg2rad(0.5)),
              speed=4.0, dt=0.2, length=40.0):
    """Drive a car straight along the x axis and record what a noisy sensor would report.

    detect_prob = chance each visible cone is detected in a scan
    false_rate  = average number of false (ghost) detections per scan
    pose_std    = noise added to the pose handed to the mapper (x m, y m, yaw rad)
    """
    rng = np.random.default_rng(seed)        # fixed seed -> same "random" numbers every run
    n = int(length / (speed * dt))           # number of time steps (40 m / 0.8 m = 50)
    # True car poses: x grows by speed*dt each step, y = 0, facing +x.
    truth = np.array([[speed * dt * k, 0.0, 0.0] for k in range(n + 1)])
    pose_cov = np.diag(np.square(pose_std))
    poses, scans = {}, {}
    for k in range(1, n + 1):
        # The mapper gets a slightly wrong pose, like a real estimator would give it.
        noisy = truth[k] + rng.normal(0.0, pose_std)
        poses[k] = PoseEstimate(k, k * dt, float(noisy[0]), float(noisy[1]), float(wrap(noisy[2])), pose_cov)

        obs = []
        # Real cones: measured from the TRUE pose (that is where the sensor really is).
        for tid, (x, y, col) in cones.items():
            r, b = cartesian_to_polar(world_to_local([x, y], truth[k]))
            # Only if in range, in the field of view, and the detector did not miss it.
            if R_MIN <= r <= R_MAX and abs(b) <= FOV and rng.random() <= detect_prob:
                obs.append(ConeObservation(max(0.1, r + rng.normal(0, range_std)),
                                           float(wrap(b + rng.normal(0, bearing_std))), col, tid))
        # False detections: random position in front of the car, random colour,
        # truth_id None (there is no real cone behind them).
        for _ in range(rng.poisson(false_rate)):
            obs.append(ConeObservation(float(rng.uniform(2.0, 15.0)),
                                       float(rng.uniform(-np.deg2rad(60), np.deg2rad(60))),
                                       str(rng.choice(["blue", "yellow"])), None))
        # Shuffle so the mapper cannot rely on detections arriving in a fixed order.
        rng.shuffle(obs)
        scans[k] = obs
    return Scenario(name, description, cones, poses, scans, range_std, bearing_std, truth[:, :2])


def focused_scenarios():
    """The five focused test cases from the task plan (plus false detections)."""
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
# The three noise settings used in the Week 1 report (same seeds and numbers).
WEEK1_SETTINGS = {
    "base": dict(),
    "high_noise": dict(label="high_noise", seed=43, speed_noise=.25, turn_noise=.023, range_noise=.29,
                       bearing_noise=.05, speed_bias=.11, turn_bias=.014),
    "dropout": dict(label="dropout", seed=44, detect_prob=.38),
}
# (range noise m, bearing noise rad) of each setting, given to the mapper as its
# sensor model, the way Perception would tell us how noisy their detections are.
SENSOR_MODEL = {"base": (0.16, np.deg2rad(1.5)), "high_noise": (0.29, 0.05), "dropout": (0.16, np.deg2rad(1.5))}


def _scans_from_dataset(d):
    """Week 1 detection table -> {step: [ConeObservation, ...]}."""
    scans = {}
    for k, g in d["observations"].groupby("step"):
        # cone_id_eval_only goes into truth_id: used for scoring, never by the mapper.
        scans[int(k)] = [ConeObservation(float(r.range_m), float(r.bearing_rad), r.color, r.cone_id_eval_only)
                         for r in g.itertuples(index=False)]
    return scans


def _truth_poses(d):
    """Pose source 'truth': the perfect pose with a tiny uncertainty (best case for the mapper)."""
    t = d["truth"]
    cov = np.diag([1e-4, 1e-4, 1e-6])
    return {int(r.step): PoseEstimate(int(r.step), float(r.time_s), float(r.x), float(r.y), float(r.yaw_rad), cov)
            for r in t.itertuples(index=False)}


def _dr_poses(d, sigma_speed=.14, sigma_yaw_rate=.017):
    """Dead reckoning with its covariance grown by the same motion-noise model as the EKF."""
    # Pose source 'dr': add up speed and yaw-rate readings only. Nothing corrects
    # it, so both the error and the reported uncertainty keep growing.
    x = np.zeros(3)
    P = np.diag([.03**2, .03**2, np.deg2rad(.5)**2])
    times = d["truth"].time_s.to_numpy()
    out = {0: PoseEstimate(0, 0.0, 0.0, 0.0, 0.0, P.copy())}
    for k, (v, w, dt) in enumerate(d["odom"][["v_mps", "yaw_rate_rps", "dt_s"]].to_numpy(), 1):
        F, G = jacobians(x, v, w, dt)          # how errors spread during this step
        x = motion_step(x, v, w, dt)           # move the pose
        # Old uncertainty carried forward + new uncertainty from noisy readings.
        P = F @ P @ F.T + G @ np.diag([sigma_speed**2, sigma_yaw_rate**2]) @ G.T
        out[k] = PoseEstimate(k, float(times[k]), float(x[0]), float(x[1]), float(x[2]), P.copy())
    return out


def ekf_poses(d):
    """Estimated pose from the team's Week 1 EKF (pose + pose covariance at every step).

    Stand-in for Fateen's Task 2 estimator until its output is available in the
    agreed CSV format (see interfaces.poses_from_dataframe).
    """
    # Pose source 'ekf': run the Week 1 EKF-SLAM and keep only its car pose
    # (first 3 numbers of its state) and the matching 3x3 corner of its covariance.
    est = EKFSLAM()
    times = d["truth"].time_s.to_numpy()
    obs = {int(k): list(v[["range_m", "bearing_rad", "color"]].itertuples(index=False, name=None))
           for k, v in d["observations"].groupby("step")}
    out = {0: PoseEstimate(0, 0.0, *est.x[:3], est.P[:3, :3].copy())}
    for k, (v, w, dt) in enumerate(d["odom"][["v_mps", "yaw_rate_rps", "dt_s"]].to_numpy(), 1):
        est.predict(v, w, dt)              # move using speed and yaw rate
        est.observe(obs.get(k, []))        # correct using the cones seen at this step
        out[k] = PoseEstimate(k, float(times[k]), float(est.x[0]), float(est.x[1]), float(est.x[2]),
                              est.P[:3, :3].copy())
    return out


def full_track_scenario(setting="base", pose_source="ekf", dataset=None, poses=None):
    """One lap of the Week 1 track (46 cones).

    setting     = "base", "high_noise" or "dropout"
    pose_source = "truth", "ekf" or "dr" (ignored if 'poses' is given directly,
                  e.g. poses loaded from the estimator's CSV)
    """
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
    # Give the mapper the scenario's sensor noise (in real use, Perception's numbers).
    cfg = replace(config, range_std=scenario.range_std, bearing_std=scenario.bearing_std)
    m = ConeMapper(cfg)
    # Feed the scans in time order, each with the pose from the same step.
    for k in sorted(scenario.scans):
        if k in scenario.poses:
            m.update(scenario.poses[k], scenario.scans[k])
    return m
