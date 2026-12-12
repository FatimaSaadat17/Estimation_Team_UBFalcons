import numpy as np
import pandas as pd
import pytest

from task1_motion_validation import validation


@pytest.mark.parametrize("motion,midpoint,endpoint", [
    ("straight", (8.0, 0.0, 0.0), (16.0, 0.0, 0.0)),
    ("turning", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ("stationary", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
])
def test_fixed_seed_replays_week1_motion(motion, midpoint, endpoint):
    odom, observations, truth = validation.simulate(motion, 42)
    for actual, repeated in zip((odom, observations, truth), validation.simulate(motion, 42)):
        pd.testing.assert_frame_equal(actual, repeated)
    assert not odom.equals(validation.simulate(motion, 43)[0])
    np.testing.assert_allclose(truth.loc[40, validation.POSE_COLUMNS], midpoint, atol=1e-12)
    np.testing.assert_allclose(truth.loc[80, validation.POSE_COLUMNS], endpoint, atol=1e-12)
    if motion == "turning":
        np.testing.assert_allclose(truth.loc[10, validation.POSE_COLUMNS],
                                   (4 / np.pi, 4 / np.pi, np.pi / 2), atol=1e-12)
    assert set(observations.columns) == {"step", "time_s", "range_m", "bearing_rad", "color"}


def test_reference_needs_no_truth_and_prediction_alone_matches_dead_reckoning(tmp_path, monkeypatch):
    case = "straight_42"
    case_dir = tmp_path / case
    case_dir.mkdir()
    odom, observations, _ = validation.simulate("straight", 42)
    odom.to_csv(case_dir / "odom.csv", index=False)
    observations.iloc[:0].to_csv(case_dir / "observations.csv", index=False)
    monkeypatch.setattr(validation, "cases", lambda: iter([("straight", 42, case)]))

    out = tmp_path / "reference"
    validation.write_reference(tmp_path, out)
    expected = validation.integrate(odom[validation.CONTROL_COLUMNS].to_numpy())
    actual = pd.read_csv(out / f"{case}.csv")
    np.testing.assert_allclose(actual[validation.POSE_COLUMNS], expected, atol=1e-12)


@pytest.mark.parametrize("column,value,message", [
    ("step", 0, "one pose per odometry step"),
    ("t", 0.15, "timestamps must match"),
    ("yaw", np.inf, "pose columns must be finite"),
])
def test_rejects_misaligned_or_invalid_pose_csv(tmp_path, column, value, message):
    _, _, truth = validation.simulate("straight", 42)
    invalid = truth.copy()
    invalid.loc[1, column] = value
    path = tmp_path / "poses.csv"
    invalid.to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        validation.read_aligned_poses(path, truth)
