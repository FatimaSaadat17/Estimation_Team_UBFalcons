#!/usr/bin/env python3
"""Build the cone map from the estimator's pose output (the Task 2 -> Task 3 connection).

Inputs (CSV, agreed formats - see docs/pose_interface.md):
  --poses         estimator output: step, t, x, y, yaw [, cov_xx, cov_xy, cov_xyaw, cov_yy, cov_yyaw, cov_yawyaw]
  --observations  cone detections:  step, range_m, bearing_rad, color   (Week 1 schema)
Outputs:
  --out           map JSON in the hand-over format for Zayd (docs/map_interface.md);
                  a CSV with the same cones is written next to it.

Example (from the task3_cone_association folder, using the example files):
  python scripts/map_from_csv.py --poses results/example_estimator_poses_base.csv \
      --observations ../week1_baseline/data/base_observations.csv --out results/map_from_csv.json
  (run ../week1_baseline/scripts/run_all.py first to create the Week 1 data files)
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np   # noqa: E402
import pandas as pd  # noqa: E402

from cone_mapping import ConeMapper, method_a, method_b, method_c   # noqa: E402
from cone_mapping.interfaces import ConeObservation, poses_from_dataframe, save_map_json, save_map_csv  # noqa: E402


def main(argv=None):
    # argv lets the tests call main([...]) directly; normally the options come
    # from the command line.
    # --- 1. Read the command-line options ---
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--poses", required=True)
    p.add_argument("--observations", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--method", choices=["A", "B", "C"], default="C")
    p.add_argument("--range-std", type=float, default=0.16, help="Perception range noise (m)")
    p.add_argument("--bearing-std-deg", type=float, default=1.5, help="Perception bearing noise (deg)")
    a = p.parse_args(argv)

    # --- 2. Load the two input files and check the detections have the right columns ---
    poses = poses_from_dataframe(pd.read_csv(a.poses))
    obs = pd.read_csv(a.observations)
    for col in ("step", "range_m", "bearing_rad", "color"):
        if col not in obs.columns:
            p.error(f"observations missing column {col}")

    # --- 3. Set up the mapper with the chosen method and Perception's noise levels ---
    cfg = {"A": method_a, "B": method_b, "C": method_c}[a.method]()
    cfg.range_std, cfg.bearing_std = a.range_std, np.deg2rad(a.bearing_std_deg)
    mapper = ConeMapper(cfg)
    # --- 4. Feed the detections in, one scan (time step) at a time ---
    skipped = 0                          # scans with no matching pose (cannot be placed on the map)
    applied = 0                          # scans actually used to update the map
    last_applied = None                  # step of the most recent scan used
    for k, g in obs.groupby("step"):
        k = int(k)
        if k not in poses:
            skipped += 1
            continue
        # Note: any truth/id columns in the file are deliberately NOT passed to the mapper.
        scan = [ConeObservation(float(r.range_m), float(r.bearing_rad), str(r.color)) for r in g.itertuples(index=False)]
        mapper.update(poses[k], scan)
        applied += 1
        last_applied = k

    # --- 5. Save the final map (JSON for Zayd + the same data as CSV) and report ---
    # Header, as Zayd's map contract (weeks/week-02/zayd/map_contract.md) asks:
    #   stamp = pose time of the last scan applied (when the map last changed), so the map
    #           never looks fresher than it is, even if the last poses had no detections;
    #   seq   = how many scans were applied (not the step number, which counts poses).
    # With no scan applied, the map is empty as of the first pose.
    stamp = poses[last_applied].t if last_applied is not None else poses[min(poses)].t
    save_map_json(mapper.confirmed(), a.out, stamp, applied)
    save_map_csv(mapper.confirmed(), os.path.splitext(a.out)[0] + ".csv")
    print(f"{cfg.name}: {len(mapper.confirmed())} cones published "
          f"({len(mapper.cones) - len(mapper.confirmed())} still tentative); "
          f"{skipped} scans skipped for missing pose -> {a.out}")
    return mapper


if __name__ == "__main__":
    main()
