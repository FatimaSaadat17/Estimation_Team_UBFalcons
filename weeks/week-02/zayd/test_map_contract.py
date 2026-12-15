"""Evidence for map_contract.md. Run from the repository root:

    python -m pytest -q weeks/week-02/zayd
"""
import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from check_map import check_map, main
from cone_mapping import ConeMapper, method_c
from cone_mapping.interfaces import ConeObservation, PoseEstimate
from scripts.map_from_csv import main as export_map

ROOT = Path(__file__).resolve().parents[3]
MAPS = [ROOT / "task2/results" / run / "map.json" for run in ("base", "dropout", "high_noise", "two_laps")]
MAPS.append(ROOT / "task3_cone_association/results/map_track_base_ekf.json")


@pytest.fixture
def sample():
    return json.loads(MAPS[0].read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", MAPS, ids=lambda p: f"{p.parent.name}-{p.stem}")
def test_exported_maps_follow_the_contract(path):
    assert check_map(json.loads(path.read_text(encoding="utf-8"))) == []


@pytest.mark.parametrize("field, value, message", [
    ("id", 1, "used twice"),
    ("x", float("nan"), "finite"),
    ("colour", "green", "colour"),
    ("covariance", [0.01, 0.0, 0.0], "4 finite numbers"),
    ("covariance", [0.02, 0.005, 0.0, 0.02], "symmetric"),
    ("covariance", [0.001, 0.0, 0.0, 0.01], "floor"),
    ("n_observations", 2, "3 or more"),
])
def test_checker_rejects_bad_cones(sample, field, value, message):
    bad = copy.deepcopy(sample)
    bad["cones"][0][field] = value
    assert any(message in p for p in check_map(bad))


def test_checker_rejects_wrong_frame_and_missing_field(sample):
    sample["header"]["frame_id"] = "base_link"
    del sample["cones"][0]["id"]
    problems = check_map(sample)
    assert any("frame_id" in p for p in problems)
    assert any("missing id" in p for p in problems)


def test_command_line_exit_codes(tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    assert main([str(MAPS[0])]) == 0
    assert main([str(MAPS[0]), str(broken)]) == 1


# The two tests below record how the code behaves today. They should be updated
# when question 7 in map_contract.md is settled.
def test_seq_is_a_step_number_not_an_update_count():
    run = ROOT / "task2/results/dropout"
    scans = pd.read_csv(run / "detections.csv").step.nunique()
    seq = json.loads((run / "map.json").read_text(encoding="utf-8"))["header"]["seq"]
    assert (scans, seq) == (145, 150)


def test_stamp_moves_on_when_detections_stop(tmp_path):
    # Poses continue to step 10, but the last scan is at step 5.
    pd.DataFrame([dict(step=k, t=k * 0.2, x=0.0, y=0.0, yaw=0.0) for k in range(11)]
                 ).to_csv(tmp_path / "poses.csv", index=False)
    pd.DataFrame([dict(step=k, range_m=5.0, bearing_rad=0.0, color="blue") for k in range(1, 6)]
                 ).to_csv(tmp_path / "obs.csv", index=False)
    out = tmp_path / "map.json"
    export_map(["--poses", str(tmp_path / "poses.csv"), "--observations", str(tmp_path / "obs.csv"),
                "--out", str(out)])
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["cones"][0]["last_seen_step"] == 5      # t = 1.0 s
    assert data["header"]["stamp"] == 2.0               # time of the last pose instead


def test_a_published_id_can_disappear_in_a_merge():
    mapper = ConeMapper(method_c())
    # Same colour, never seen in the same scan: two cones are published, then
    # later sightings pull the second one towards the first.
    ranges = [5.0] * 5 + [5.7] * 5 + [5.38] * 20
    published = set()
    for step, r in enumerate(ranges, 1):
        mapper.update(PoseEstimate(step, step * 0.2, 0.0, 0.0, 0.0), [ConeObservation(r, 0.0, "blue")])
        published |= {c.id for c in mapper.confirmed()}
    assert published == {0, 1}
    assert [c.id for c in mapper.confirmed()] == [0]
    assert mapper.merged_into == {1: 0}
