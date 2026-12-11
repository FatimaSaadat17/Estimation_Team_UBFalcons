"""Data formats shared with the rest of Team 2.

Two hand-over points live here:

* INPUT from Fateen (Task 2, estimator): one ``PoseEstimate`` per time step.
* OUTPUT to Zayd (Task 4, publishing): the cone map, exported by
  ``map_to_dict`` / ``save_map_json`` / ``save_map_csv``.

Frame convention (agreed in Week 1, unchanged):
    frame "map": fixed to the track, origin = vehicle pose at start,
    +X = initial forward direction, +Y = left, yaw counter-clockwise positive.
    Units: metres, radians, seconds.
Vehicle frame "base_link": +X forward, +Y left (cone observations are given
in this frame as range/bearing).
"""
# The full written description of both hand-overs is in docs/pose_interface.md
# (Fateen) and docs/map_interface.md (Zayd). If a format changes, change it here
# and in those documents together.
from dataclasses import dataclass, field
import json
import numpy as np
import pandas as pd

# Frame names, matching the usual ROS 2 names.
MAP_FRAME = "map"
VEHICLE_FRAME = "base_link"
# Colour labels we expect from Perception.
COLOURS = ("blue", "yellow", "orange", "big_orange", "unknown")

# Pose covariance used when the estimator does not supply one.
# 0.05**2 = (5 cm)^2 for x and y, (1 degree)^2 for yaw: only sensible for a
# good, drift-corrected pose. Ask the estimator for its real covariance.
DEFAULT_POSE_COV = np.diag([0.05**2, 0.05**2, np.deg2rad(1.0)**2])


# -----------------------------------------------------------------------------
# The three kinds of record passed around
# -----------------------------------------------------------------------------
@dataclass
class PoseEstimate:
    """Vehicle pose in the map frame at one time step (estimator output)."""
    step: int
    t: float                      # seconds since start
    x: float                      # metres, map frame
    y: float                      # metres, map frame
    yaw: float                    # radians, CCW from map +X
    # 3x3 uncertainty of (x, y, yaw). Diagonal = variance of each, off-diagonal =
    # how their errors are linked. The mapper uses it to size its matching gate.
    cov: np.ndarray = field(default_factory=lambda: DEFAULT_POSE_COV.copy())  # 3x3 [x,y,yaw]

    @property
    def vec(self):
        # The pose as one array [x, y, yaw], handy for maths and tests.
        return np.array([self.x, self.y, self.yaw], float)


@dataclass
class ConeObservation:
    """One cone detection, as Perception reports it (vehicle frame)."""
    range_m: float                # straight-line distance from the car, metres
    bearing_rad: float            # direction from the car's nose, radians, + = left
    colour: str
    truth_id: str | None = None   # simulator-only, used for SCORING ONLY, never by the mapper


@dataclass
class MapCone:
    """One cone in the map (mapper output)."""
    id: int                       # stable id; never reused, kept when duplicates are merged
    x: float
    y: float
    colour: str
    cov: np.ndarray               # 2x2 position covariance, map frame
    n_obs: int = 1                # how many sightings were fused into this cone
    first_step: int = 0           # step when first seen
    last_step: int = 0            # step when last seen
    confirmed: bool = False       # True = published to Planning, False = still tentative

    @property
    def pos(self):
        # Position as one array [x, y].
        return np.array([self.x, self.y])


# --------------------------------------------------------------------------
# Pose input (from Fateen)
# --------------------------------------------------------------------------
# Column names in the estimator's CSV. The covariance is stored as the six
# numbers of the upper triangle of the symmetric 3x3 matrix:
#     | xx   xy   xyaw  |
#     | .    yy   yyaw  |
#     | .    .    yawyaw|
POSE_CSV_COLUMNS = ["step", "t", "x", "y", "yaw"]
POSE_COV_COLUMNS = ["cov_xx", "cov_xy", "cov_xyaw", "cov_yy", "cov_yyaw", "cov_yawyaw"]


def poses_from_dataframe(df: pd.DataFrame) -> dict:
    """Read estimator output (agreed CSV schema) -> {step: PoseEstimate}.

    Required columns: step, t, x, y, yaw. Optional: the six upper-triangle
    covariance columns. Missing covariance -> DEFAULT_POSE_COV.
    """
    # Stop early with a clear message if a required column is missing.
    missing = [c for c in POSE_CSV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"pose table missing columns: {missing}")
    has_cov = all(c in df.columns for c in POSE_COV_COLUMNS)
    out = {}
    for r in df.itertuples(index=False):
        cov = DEFAULT_POSE_COV.copy()
        if has_cov:
            # Rebuild the full symmetric 3x3 matrix from its upper triangle.
            xx, xy, xa, yy, ya, aa = (getattr(r, c) for c in POSE_COV_COLUMNS)
            cov = np.array([[xx, xy, xa], [xy, yy, ya], [xa, ya, aa]], float)
        out[int(r.step)] = PoseEstimate(int(r.step), float(r.t), float(r.x), float(r.y), float(r.yaw), cov)
    return out


def poses_to_dataframe(poses: dict) -> pd.DataFrame:
    """The reverse: {step: PoseEstimate} -> table in the agreed CSV format."""
    rows = []
    for k in sorted(poses):
        p = poses[k]
        c = p.cov
        rows.append({"step": p.step, "t": p.t, "x": p.x, "y": p.y, "yaw": p.yaw,
                     "cov_xx": c[0, 0], "cov_xy": c[0, 1], "cov_xyaw": c[0, 2],
                     "cov_yy": c[1, 1], "cov_yyaw": c[1, 2], "cov_yawyaw": c[2, 2]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Map output (to Zayd)
# --------------------------------------------------------------------------
def map_to_dict(cones, stamp: float, seq: int, confirmed_only: bool = True) -> dict:
    """Map snapshot in the agreed hand-over structure (see docs/map_interface.md)."""
    items = []
    for c in cones:
        if confirmed_only and not c.confirmed:
            continue                      # tentative cones are not published
        # Values are rounded (0.1 mm for positions) to keep the files readable.
        # "+ 0.0" turns -0.0 into 0.0 so the JSON never shows "-0.0".
        items.append({"id": int(c.id), "x": round(float(c.x), 4) + 0.0, "y": round(float(c.y), 4) + 0.0,
                      "colour": c.colour,
                      # 2x2 covariance flattened row by row: [xx, xy, yx, yy]
                      "covariance": [round(float(v), 6) + 0.0 for v in np.asarray(c.cov).ravel()],
                      "n_observations": int(c.n_obs),
                      "last_seen_step": int(c.last_step)})
    return {"header": {"frame_id": MAP_FRAME, "stamp": round(float(stamp), 3), "seq": int(seq),
                       "units": {"position": "m", "covariance": "m^2"}},
            "cones": items}


def save_map_json(cones, path, stamp, seq, confirmed_only=True):
    """Write the map snapshot to a JSON file (format above)."""
    with open(path, "w") as f:
        json.dump(map_to_dict(cones, stamp, seq, confirmed_only), f, indent=2)


def save_map_csv(cones, path, confirmed_only=True):
    """Write the same map as a CSV table (one row per cone), handy for spreadsheets and plots."""
    rows = [{"id": c.id, "x": c.x, "y": c.y, "colour": c.colour,
             "cov_xx": c.cov[0, 0], "cov_xy": c.cov[0, 1], "cov_yy": c.cov[1, 1],
             "n_observations": c.n_obs, "confirmed": c.confirmed}
            for c in cones if (c.confirmed or not confirmed_only)]
    # Passing the column list keeps the header even when the map is empty.
    pd.DataFrame(rows, columns=["id", "x", "y", "colour", "cov_xx", "cov_xy", "cov_yy",
                                "n_observations", "confirmed"]).to_csv(path, index=False)
