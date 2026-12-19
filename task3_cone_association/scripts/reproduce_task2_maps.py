#!/usr/bin/env python3
"""Reproduce the "source = task2" rows of Fateen's maps.csv from his exported poses.

Week 4 T1 check: Method C, fed with the Task 2 estimator's poses (poses.csv), must give the
same map and the same scores that Task 2 saved. (In maps.csv the "ekf" rows are the older
Week 1 estimator; only the "task2" rows are checked here.)

For each run (base, high_noise, dropout) it:
  1. checks that the regenerated Week 1 detections are the ones Task 2 saved (detections.csv),
     so both sides used the same input;
  2. runs Method C on Task 2's poses and scores the map against the true cone positions
     (truth is used only for scoring, never by the mapper);
  3. compares every score with maps.csv, and the cone list with Task 2's saved map.json;
  4. writes the table to results/task2_reproduction.csv.

Run from the task3_cone_association folder:
  python scripts/reproduce_task2_maps.py --task2-results ../task2/results
Exit code 0 = everything matches, 1 = something differs (listed on screen).
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np   # noqa: E402
import pandas as pd  # noqa: E402

from cone_mapping import method_c                                           # noqa: E402
from cone_mapping.evaluation import score_map                               # noqa: E402
from cone_mapping.interfaces import poses_from_dataframe                    # noqa: E402
from cone_mapping.scenarios import full_track_scenario, run                 # noqa: E402

RUNS = ["base", "high_noise", "dropout"]
# Scores compared with maps.csv. Counts must match exactly; distances to 1 micrometre.
COUNTS = ["map_cones", "true_cones_seen", "duplicates", "false_cones", "missed_cones",
          "merged_cones", "real_sightings", "wrong_associations", "split_sightings",
          "unpublished_sightings"]
FLOATS = ["incorrect_association_rate", "position_rmse_m", "position_max_m"]


def reproduce(task2_results):
    """Return (table, problems). table has one row per run with our scores and the check results."""
    saved = pd.read_csv(os.path.join(task2_results, "maps.csv"))
    saved = saved[saved.source == "task2"].set_index("run")
    rows, problems = [], []
    for name in RUNS:
        folder = os.path.join(task2_results, name)
        poses = poses_from_dataframe(pd.read_csv(os.path.join(folder, "poses.csv")))
        sc = full_track_scenario(name, "task2", poses=poses)

        # 1. Same detections as Task 2 used?
        det = pd.read_csv(os.path.join(folder, "detections.csv"))
        ours = sorted((k, round(o.range_m, 9), round(o.bearing_rad, 9), o.colour)
                      for k, scan in sc.scans.items() for o in scan)
        theirs = sorted((int(r.step), round(r.range_m, 9), round(r.bearing_rad, 9), r.color)
                        for r in det.itertuples(index=False))
        same_input = ours == theirs
        if not same_input:
            problems.append(f"{name}: regenerated detections differ from detections.csv")

        # 2. Method C on Task 2's poses, scored against the true cones.
        mapper = run(sc, method_c())
        score = score_map(mapper, sc.true_cones)

        # 3a. Same scores as maps.csv?
        want = saved.loc[name]
        for k in COUNTS:
            if int(score[k]) != int(want[k]):
                problems.append(f"{name}: {k} is {score[k]}, maps.csv has {want[k]}")
        for k in FLOATS:
            if abs(float(score[k]) - float(want[k])) > 1e-6:
                problems.append(f"{name}: {k} is {score[k]:.6f}, maps.csv has {want[k]:.6f}")

        # 3b. Same cones as Task 2's saved map.json (positions are rounded to 0.1 mm there)?
        exported = json.load(open(os.path.join(folder, "map.json")))["cones"]
        mine = sorted((c.id, c.colour, c.x, c.y) for c in mapper.confirmed())
        same_map = [(c["id"], c["colour"]) for c in exported] == [(i, col) for i, col, _, _ in mine] and \
            all(np.hypot(c["x"] - x, c["y"] - y) < 1e-3 for c, (_, _, x, y) in zip(exported, mine))
        if not same_map:
            problems.append(f"{name}: cones differ from map.json")

        rows.append(dict(run=name, source="task2", **{k: score[k] for k in COUNTS + FLOATS},
                         same_detections_as_task2=same_input, matches_maps_csv=not any(
                             p.startswith(f"{name}: ") and "maps.csv" in p for p in problems),
                         matches_map_json=same_map))
    return pd.DataFrame(rows), problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task2-results", default=os.path.join(ROOT, "..", "task2", "results"),
                   help="Task 2 results folder (with maps.csv and one folder per run)")
    p.add_argument("--out", default=os.path.join(ROOT, "results", "task2_reproduction.csv"))
    a = p.parse_args(argv)
    table, problems = reproduce(a.task2_results)
    table.to_csv(a.out, index=False)
    show = table[["run", "map_cones", "duplicates", "false_cones", "missed_cones",
                  "position_rmse_m", "matches_maps_csv", "matches_map_json"]]
    print(show.to_string(index=False))
    for msg in problems:
        print("  DIFFERENT:", msg)
    print("REPRODUCED: all task2 rows of maps.csv match" if not problems else "NOT REPRODUCED")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
