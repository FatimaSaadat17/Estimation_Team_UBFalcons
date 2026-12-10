"""Tests for Task 3 (cone association and mapping). Run: python -m pytest -q"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cone_mapping import ConeMapper, PoseEstimate, ConeObservation, method_a, method_b, method_c  # noqa: E402
from cone_mapping.cone_map import sighting_in_map                                                 # noqa: E402
from cone_mapping.interfaces import (map_to_dict, poses_from_dataframe, poses_to_dataframe,       # noqa: E402
                                     DEFAULT_POSE_COV)
from cone_mapping.evaluation import score_map                                                     # noqa: E402
from cone_mapping.scenarios import focused_scenarios, full_track_scenario, run                    # noqa: E402

SMALL = np.diag([1e-4, 1e-4, 1e-6])
ALL = [method_a, method_b, method_c]


def pose(k=1, x=0.0, y=0.0, yaw=0.0, cov=SMALL):
    return PoseEstimate(k, 0.2 * k, x, y, yaw, cov)


def seen_from(p, cx, cy, colour="blue", tid=None):
    dx, dy = cx - p.x, cy - p.y
    c, s = np.cos(-p.yaw), np.sin(-p.yaw)
    lx, ly = c * dx - s * dy, s * dx + c * dy
    return ConeObservation(float(np.hypot(lx, ly)), float(np.arctan2(ly, lx)), colour, tid)


# ------------------------------------------------------------- frames / geometry
def test_frame_convention_y_is_left_and_yaw_ccw():
    # car at (10, 0) facing +90 deg (towards +Y); a cone 3 m straight ahead is at (10, 3)
    p, _C = sighting_in_map(pose(x=10, yaw=np.pi / 2), ConeObservation(3.0, 0.0, "blue"), np.diag([0.01, 1e-4]))
    assert np.allclose(p, [10, 3])
    # a cone at bearing +90 deg (to the car's LEFT) from a car facing +X is at +Y
    p, _C = sighting_in_map(pose(), ConeObservation(2.0, np.pi / 2, "blue"), np.diag([0.01, 1e-4]))
    assert np.allclose(p, [0, 2])


def test_sighting_covariance_grows_with_pose_uncertainty_and_range():
    R = np.diag([0.16**2, np.deg2rad(1.5)**2])
    _p, near = sighting_in_map(pose(), ConeObservation(3, 0, "blue"), R)
    _p, far = sighting_in_map(pose(), ConeObservation(15, 0, "blue"), R)
    _p, unsure = sighting_in_map(pose(cov=np.diag([0.5, 0.5, 0.01])), ConeObservation(3, 0, "blue"), R)
    assert np.trace(far) > np.trace(near)
    assert np.trace(unsure) > np.trace(near)


# ------------------------------------------------------------- core behaviour
@pytest.mark.parametrize("make", ALL)
def test_one_cone_seen_many_times_is_one_map_cone(make):
    m = ConeMapper(make())
    for k, x in enumerate(np.linspace(0, 6, 12), 1):
        p = pose(k, x)
        m.update(p, [seen_from(p, 10, 2)])
    assert len(m.confirmed()) == 1
    assert m.confirmed()[0].n_obs == 12
    assert np.allclose(m.confirmed()[0].pos, [10, 2], atol=1e-6)


@pytest.mark.parametrize("make", ALL)
def test_colour_keeps_different_cones_apart(make):
    m = ConeMapper(make())
    for k in range(1, 5):
        p = pose(k)
        m.update(p, [seen_from(p, 10, 0.0, "blue")])
        m.update(p, [seen_from(p, 10, 0.16, "yellow")])
    assert sorted(c.colour for c in m.confirmed()) == ["blue", "yellow"]


@pytest.mark.parametrize("make", [method_b, method_c])
def test_same_colour_cones_seen_together_stay_separate(make):
    m = ConeMapper(make())
    for k in range(1, 8):
        p = pose(k, 0.3 * k)
        m.update(p, [seen_from(p, 10, 2.0), seen_from(p, 10.6, 2.0)])
    assert len(m.confirmed()) == 2


def test_method_c_needs_three_sightings_before_publishing():
    m = ConeMapper(method_c())
    p = pose(1)
    m.update(p, [seen_from(p, 10, 2)])
    assert m.confirmed() == []                 # one sighting: tentative only
    m.update(pose(2), [seen_from(pose(2), 10, 2)])
    m.update(pose(3), [seen_from(pose(3), 10, 2)])
    assert len(m.confirmed()) == 1


def test_method_c_drops_one_off_false_detection():
    m = ConeMapper(method_c())
    m.update(pose(1), [seen_from(pose(1), 10, 2), seen_from(pose(1), 7, -5, "yellow")])   # second is a ghost
    for k in range(2, 30):
        m.update(pose(k), [seen_from(pose(k), 10, 2)])
    assert len(m.cones) == 1 and len(m.confirmed()) == 1


def test_missed_detections_do_not_delete_a_published_cone():
    m = ConeMapper(method_c())
    for k in range(1, 5):
        m.update(pose(k), [seen_from(pose(k), 10, 2)])
    for k in range(5, 60):                      # cone not detected for 11 s
        m.update(pose(k), [])
    assert len(m.confirmed()) == 1


def _two_uncertain_entries(covisible):
    """Two same-colour map entries 0.5 m apart, each with 0.3 m position uncertainty."""
    from cone_mapping.interfaces import MapCone
    m = ConeMapper(method_c())
    cov = np.diag([0.09, 0.09])
    m.cones = [MapCone(0, 10.0, 2.0, "blue", cov.copy(), 5, 1, 5, True),
               MapCone(1, 10.0, 2.5, "blue", cov.copy(), 4, 6, 9, True)]
    m._next_id = 2
    m._covisible = {0: {1} if covisible else set(), 1: {0} if covisible else set()}
    m._merge_duplicates({1})
    return m


def test_merge_joins_statistically_identical_entries():
    m = _two_uncertain_entries(covisible=False)
    assert len(m.cones) == 1 and m.merged_into == {1: 0}
    assert m.cones[0].n_obs == 9 and np.isclose(m.cones[0].y, 2.25)


def test_merge_never_joins_cones_seen_in_the_same_scan():
    m = _two_uncertain_entries(covisible=True)
    assert len(m.cones) == 2 and m.merged_into == {}


def test_merging_reduces_duplicates_on_a_real_scenario():
    from dataclasses import replace
    sc = [s for s in focused_scenarios() if s.name == "missed_detections"][0]
    with_merge = run(sc, method_c())
    without = run(sc, replace(method_c(), merge=False))
    assert len(with_merge.merged_into) > 0
    assert score_map(with_merge, sc.true_cones)["duplicates"] < score_map(without, sc.true_cones)["duplicates"]


def test_mapper_never_uses_truth_ids():
    sc = focused_scenarios()[2]
    m1 = run(sc, method_c())
    for scan in sc.scans.values():
        for o in scan:
            o.truth_id = "HIDDEN"
    m2 = run(sc, method_c())
    assert [(c.x, c.y, c.colour) for c in m1.cones] == [(c.x, c.y, c.colour) for c in m2.cones]


# ------------------------------------------------------------- interfaces
def test_pose_csv_round_trip_with_and_without_covariance():
    poses = {k: PoseEstimate(k, 0.2 * k, k * 1.0, -k * 0.5, 0.1 * k, np.diag([0.01, 0.02, 0.003])) for k in range(1, 4)}
    df = poses_to_dataframe(poses)
    back = poses_from_dataframe(df)
    assert np.allclose(back[2].vec, poses[2].vec) and np.allclose(back[2].cov, poses[2].cov)
    minimal = poses_from_dataframe(df[["step", "t", "x", "y", "yaw"]])
    assert np.allclose(minimal[3].cov, DEFAULT_POSE_COV)
    with pytest.raises(ValueError):
        poses_from_dataframe(df.drop(columns=["yaw"]))


def test_map_output_format():
    m = ConeMapper(method_c())
    for k in range(1, 5):
        m.update(pose(k), [seen_from(pose(k), 10, 2), seen_from(pose(k), 10, -2, "yellow")])
    d = map_to_dict(m.cones, stamp=0.8, seq=4)
    assert d["header"]["frame_id"] == "map"
    assert len(d["cones"]) == 2
    c = d["cones"][0]
    assert set(c) == {"id", "x", "y", "colour", "covariance", "n_observations", "last_seen_step"}
    assert len(c["covariance"]) == 4
    json.dumps(d)                                   # must be valid JSON


def test_map_from_csv_script(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import map_from_csv
    sc = full_track_scenario("base", "ekf")
    poses_to_dataframe(sc.poses).to_csv(tmp_path / "poses.csv", index=False)
    rows = [{"step": k, "range_m": o.range_m, "bearing_rad": o.bearing_rad, "color": o.colour,
             "cone_id_eval_only": o.truth_id} for k, scan in sc.scans.items() for o in scan]
    pd.DataFrame(rows).to_csv(tmp_path / "obs.csv", index=False)
    m = map_from_csv.main(["--poses", str(tmp_path / "poses.csv"), "--observations", str(tmp_path / "obs.csv"),
                           "--out", str(tmp_path / "map.json")])
    out = json.load(open(tmp_path / "map.json"))
    assert len(out["cones"]) == 46 == len(m.confirmed())
    assert (tmp_path / "map.csv").exists()


# ------------------------------------------------------------- results (regression)
def test_method_c_beats_a_on_every_focused_scenario_except_where_both_are_near_perfect():
    for sc in focused_scenarios():
        a = score_map(run(sc, method_a()), sc.true_cones)
        c = score_map(run(sc, method_c()), sc.true_cones)
        err = lambda r: r["duplicates"] + r["false_cones"] + r["missed_cones"]
        assert err(c) <= max(err(a), 1), sc.name


def test_full_track_with_estimated_pose():
    sc = full_track_scenario("base", "ekf")
    r = score_map(run(sc, method_c()), sc.true_cones)
    assert r["map_cones"] == 46 and r["duplicates"] == 0 and r["wrong_associations"] == 0
    assert r["position_rmse_m"] < 0.25
    hn = full_track_scenario("high_noise", "ekf")
    a = score_map(run(hn, method_a()), hn.true_cones)
    c = score_map(run(hn, method_c()), hn.true_cones)
    assert c["duplicates"] < a["duplicates"] / 10


def test_scoring_counts_duplicates_and_false_cones():
    cones = {"t1": (10.0, 2.0, "blue")}
    m = ConeMapper(method_b())
    m.update(pose(1), [seen_from(pose(1), 10, 2, tid="t1")])
    m.update(pose(2), [seen_from(pose(2), 13, 2, tid="t1")])     # far away -> becomes a duplicate of t1
    m.update(pose(3), [seen_from(pose(3), 5, -5, "yellow")])     # false detection
    r = score_map(m, cones)
    assert r["duplicates"] == 1 and r["false_cones"] == 1 and r["missed_cones"] == 0
