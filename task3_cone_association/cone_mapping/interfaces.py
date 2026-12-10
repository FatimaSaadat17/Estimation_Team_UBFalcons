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
from dataclasses import dataclass, field
import json
import numpy as np
import pandas as pd

MAP_FRAME = "map"
VEHICLE_FRAME = "base_link"
COLOURS = ("blue", "yellow", "orange", "big_orange", "unknown")

# Pose covariance used when the estimator does not supply one.
DEFAULT_POSE_COV = np.diag([0.05**2, 0.05**2, np.deg2rad(1.0)**2])


@dataclass
class PoseEstimate:
    """Vehicle pose in the map frame at one time step (estimator output)."""
    step: int
    t: float                      # seconds since start
    x: float                      # metres, map frame
    y: float                      # metres, map frame
    yaw: float                    # radians, CCW from map +X
    cov: np.ndarray = field(default_factory=lambda: DEFAULT_POSE_COV.copy())  # 3x3 [x,y,yaw]

    @property
    def vec(self):
        return np.array([self.x, self.y, self.yaw], float)


@dataclass
class ConeObservation:
    """One cone detection, as Perception reports it (vehicle frame)."""
    range_m: float
    bearing_rad: float
    colour: str
    truth_id: str | None = None   # simulator-only, used for SCORING ONLY, never by the mapper


@dataclass
class MapCone:
    """One cone in the map (mapper output)."""
    id: int
    x: float
    y: float
    colour: str
    cov: np.ndarray               # 2x2 position covariance, map frame
    n_obs: int = 1
    first_step: int = 0
    last_step: int = 0
    confirmed: bool = False

    @property
    def pos(self):
        return np.array([self.x, self.y])


# --------------------------------------------------------------------------
# Pose input (from Fateen)
# --------------------------------------------------------------------------
POSE_CSV_COLUMNS = ["step", "t", "x", "y", "yaw"]
POSE_COV_COLUMNS = ["cov_xx", "cov_xy", "cov_xyaw", "cov_yy", "cov_yyaw", "cov_yawyaw"]


def poses_from_dataframe(df: pd.DataFrame) -> dict:
    """Read estimator output (agreed CSV schema) -> {step: PoseEstimate}.

    Required columns: step, t, x, y, yaw. Optional: the six upper-triangle
    covariance columns. Missing covariance -> DEFAULT_POSE_COV.
    """
    missing = [c for c in POSE_CSV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"pose table missing columns: {missing}")
    has_cov = all(c in df.columns for c in POSE_COV_COLUMNS)
    out = {}
    for r in df.itertuples(index=False):
        cov = DEFAULT_POSE_COV.copy()
        if has_cov:
            xx, xy, xa, yy, ya, aa = (getattr(r, c) for c in POSE_COV_COLUMNS)
            cov = np.array([[xx, xy, xa], [xy, yy, ya], [xa, ya, aa]], float)
        out[int(r.step)] = PoseEstimate(int(r.step), float(r.t), float(r.x), float(r.y), float(r.yaw), cov)
    return out


def poses_to_dataframe(poses: dict) -> pd.DataFrame:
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
            continue
        items.append({"id": int(c.id), "x": round(float(c.x), 4) + 0.0, "y": round(float(c.y), 4) + 0.0,
                      "colour": c.colour,
                      "covariance": [round(float(v), 6) + 0.0 for v in np.asarray(c.cov).ravel()],
                      "n_observations": int(c.n_obs),
                      "last_seen_step": int(c.last_step)})
    return {"header": {"frame_id": MAP_FRAME, "stamp": round(float(stamp), 3), "seq": int(seq),
                       "units": {"position": "m", "covariance": "m^2"}},
            "cones": items}


def save_map_json(cones, path, stamp, seq, confirmed_only=True):
    with open(path, "w") as f:
        json.dump(map_to_dict(cones, stamp, seq, confirmed_only), f, indent=2)


def save_map_csv(cones, path, confirmed_only=True):
    rows = [{"id": c.id, "x": c.x, "y": c.y, "colour": c.colour,
             "cov_xx": c.cov[0, 0], "cov_xy": c.cov[0, 1], "cov_yy": c.cov[1, 1],
             "n_observations": c.n_obs, "confirmed": c.confirmed}
            for c in cones if (c.confirmed or not confirmed_only)]
    pd.DataFrame(rows, columns=["id", "x", "y", "colour", "cov_xx", "cov_xy", "cov_yy",
                                "n_observations", "confirmed"]).to_csv(path, index=False)
