#!/usr/bin/env python3
"""Check exported cone maps against the fields in map_contract.md.

    python weeks/week-02/zayd/check_map.py task2/results/two_laps/map.json

Uses only the standard library. Exits with 1 if any map breaks the contract.
This checks one file at a time, so it cannot tell whether stamp and seq refer
to the last applied scan.
"""
import json
import math
import sys

COLOURS = {"blue", "yellow", "orange", "big_orange", "unknown"}
UNITS = {"position": "m", "covariance": "m^2"}
CONE_FIELDS = {"id", "x", "y", "colour", "covariance", "n_observations", "last_seen_step"}
MIN_SIGHTINGS = 3          # method C publishes a cone after 3 sightings
MIN_VARIANCE = 0.1 ** 2    # the mapper never claims better than 0.1 m
ROUNDING = 2e-6            # covariances are exported with 6 decimals


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def is_count(v, minimum=0):
    return isinstance(v, int) and not isinstance(v, bool) and v >= minimum


def check_covariance(cov):
    if not (isinstance(cov, list) and len(cov) == 4 and all(map(is_number, cov))):
        return "covariance must be 4 finite numbers"
    xx, xy, yx, yy = cov
    if abs(xy - yx) > ROUNDING:
        return "covariance must be symmetric"
    # Smallest eigenvalue of a symmetric 2x2 matrix: variance along the narrowest axis.
    smallest = (xx + yy) / 2 - math.hypot((xx - yy) / 2, xy)
    if smallest < MIN_VARIANCE - ROUNDING:
        return "covariance is below the 0.1 m floor"
    return None


def check_map(data):
    """Return a list of problems; an empty list means the map is valid."""
    if not isinstance(data, dict):
        return ["map must be a JSON object"]
    header, cones = data.get("header"), data.get("cones")
    problems = []
    if isinstance(header, dict):
        if header.get("frame_id") != "map":
            problems.append("header: frame_id must be 'map'")
        if not is_number(header.get("stamp")) or header["stamp"] < 0:
            problems.append("header: stamp must be a time in seconds, 0 or later")
        if not is_count(header.get("seq")):
            problems.append("header: seq must be a whole number, 0 or higher")
        if header.get("units") != UNITS:
            problems.append("header: units must be m and m^2")
    else:
        problems.append("header is missing")
    if not isinstance(cones, list):
        return problems + ["cones must be a list"]

    seen = set()
    for i, cone in enumerate(cones):
        where = f"cones[{i}]"
        if not isinstance(cone, dict):
            problems.append(f"{where}: must be an object")
            continue
        missing = CONE_FIELDS - cone.keys()
        if missing:
            problems.append(f"{where}: missing {', '.join(sorted(missing))}")
            continue
        if not is_count(cone["id"]):
            problems.append(f"{where}: id must be a whole number, 0 or higher")
        elif cone["id"] in seen:
            problems.append(f"{where}: id {cone['id']} is used twice")
        else:
            seen.add(cone["id"])
        if not (is_number(cone["x"]) and is_number(cone["y"])):
            problems.append(f"{where}: x and y must be finite numbers")
        if not isinstance(cone["colour"], str) or cone["colour"] not in COLOURS:
            problems.append(f"{where}: unexpected colour {cone['colour']!r}")
        if not is_count(cone["n_observations"], MIN_SIGHTINGS):
            problems.append(f"{where}: n_observations must be {MIN_SIGHTINGS} or more")
        if not is_count(cone["last_seen_step"]):
            problems.append(f"{where}: last_seen_step must be a whole number, 0 or higher")
        bad_cov = check_covariance(cone["covariance"])
        if bad_cov:
            problems.append(f"{where}: {bad_cov}")
    return problems


def main(paths):
    if not paths:
        print("usage: python check_map.py MAP.json [MAP.json ...]")
        return 2
    failed = False
    for path in paths:
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            problems = check_map(data)
        except (OSError, ValueError) as e:
            data, problems = None, [f"cannot read map: {e}"]
        if problems:
            failed = True
            print(f"FAIL {path}")
            for p in problems:
                print(f"  - {p}")
        else:
            print(f"OK   {path} ({len(data['cones'])} cones)")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
