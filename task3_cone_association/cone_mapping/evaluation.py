"""Scoring a cone map against simulator ground truth (evaluation only).

Every sighting carries the id of the real cone that produced it (simulator
only). After a run we look at which map cone each sighting ended up in:

* primary cone of a real cone T = the published map cone holding the most
  sightings of T (and whose own majority is T).
* duplicate  = an extra published map cone whose majority is a real cone
  that already has a primary cone          -> "one cone counted twice"
* wrong association = a sighting that ended up in a published map cone
  whose majority is a DIFFERENT real cone  -> "two cones merged"
* split sighting = a sighting of T that ended up in a duplicate of T
* missed = a real cone that was seen at least once but has no primary cone
* false cone = a published map cone built only from false detections
"""
# -----------------------------------------------------------------------------
# WORKED EXAMPLE
#   Real cone "b01" is seen 10 times. The mapper puts 8 of those sightings into
#   map cone 4 and 2 into map cone 9 (it failed to recognise them).
#     - map cone 4 is the PRIMARY cone of b01 (it holds the most b01 sightings)
#     - map cone 9 is a DUPLICATE of b01
#     - the 2 sightings in cone 9 are SPLIT sightings (incorrect associations)
#   If map cone 4 also contained 1 sighting of real cone "b02", that sighting is
#   a WRONG association (b02 was merged into b01's cone).
#
# This file is the only place that looks at the true cone ids. The mapper
# itself never uses them (tests/test_task3.py checks this).
# -----------------------------------------------------------------------------
from collections import Counter, defaultdict
import numpy as np

# Label used for sightings that came from a false detection (no real cone behind them).
FALSE_ID = "__false__"


def score_map(mapper, true_cones: dict, published_only: bool = True, return_labels: bool = False):
    """true_cones: {truth_id: (x, y, colour)}.

    Returns the metrics dict, or (metrics, labels) with labels = {map cone id:
    "correct" | "duplicate" | "false"} when return_labels is True.
    """
    # Which map cones do we score? Normally only the published ones, because
    # that is what Planning receives.
    cones = mapper.confirmed() if published_only else list(mapper.cones)
    live = {c.id: c for c in cones}

    # --- 1. For every map cone, collect the true ids of the sightings it holds ---
    members = defaultdict(list)          # map cone id -> truth ids of its sightings
    seen = Counter()                     # real cone id -> how many times it was seen
    for _step, tid, cid, _new in mapper.log:
        tid = tid if tid is not None else FALSE_ID
        if tid != FALSE_ID:
            seen[tid] += 1
        # The sighting may have gone into a cone that was later merged into another.
        cid = mapper.resolve(cid)
        if cid in live:
            members[cid].append(tid)

    # --- 2. Each map cone "belongs" to the real cone that most of its sightings came from ---
    majority = {}
    for cid, tids in members.items():
        majority[cid] = Counter(tids).most_common(1)[0][0]

    # --- 3. For each real cone, pick ONE map cone as its primary ---
    # primary cone per real cone: the map cone with the most sightings of it
    best = {}
    for cid, tids in members.items():
        maj = majority[cid]
        if maj == FALSE_ID:
            continue
        n = tids.count(maj)
        if maj not in best or n > best[maj][1]:
            best[maj] = (cid, n)
    primary = {t: cid for t, (cid, _n) in best.items()}
    primary_ids = set(primary.values())

    # --- 4. Count the map-level errors ---
    # Duplicate: belongs to a real cone but is not that cone's primary.
    duplicates = sum(1 for cid in members if majority[cid] != FALSE_ID and cid not in primary_ids)
    # False cone: made mostly of false detections.
    false_cones = sum(1 for cid in members if majority[cid] == FALSE_ID)

    # --- 5. Count the sighting-level errors ---
    wrong = split = correct = 0
    for cid, tids in members.items():
        maj = majority[cid]
        for t in tids:
            if t == FALSE_ID:
                continue
            if t != maj:
                wrong += 1          # sighting of another real cone mixed in (merge)
            elif cid in primary_ids:
                correct += 1        # in the right cone
            else:
                split += 1          # in a duplicate of the right cone
    real_sightings = sum(seen.values())
    # Sightings in cones that were never published (still tentative or dropped).
    unpublished = real_sightings - (wrong + split + correct)
    # Missed: seen at least once, but no published map cone represents it.
    missed = sum(1 for t in seen if t not in primary)
    # Map cones containing sightings of more than one real cone.
    merged_cones = sum(1 for cid, tids in members.items()
                       if len({t for t in tids if t != FALSE_ID}) > 1)

    # --- 6. Position accuracy: distance from each primary cone to its real position ---
    errs = []
    for t, cid in primary.items():
        if t in true_cones:
            tx, ty, _c = true_cones[t]
            errs.append(np.hypot(live[cid].x - tx, live[cid].y - ty))

    # --- 7. A label for each published cone (used to colour the map plots) ---
    labels = {}
    for cid in live:
        if cid not in members:
            labels[cid] = "false"
        elif majority[cid] == FALSE_ID:
            labels[cid] = "false"
        elif cid in primary_ids:
            labels[cid] = "correct"
        else:
            labels[cid] = "duplicate"
    metrics = {
        "method": mapper.cfg.name,
        "map_cones": len(cones),
        "true_cones_seen": len(seen),
        "duplicates": int(duplicates),
        "false_cones": int(false_cones),
        "missed_cones": int(missed),
        "merged_cones": int(merged_cones),
        "real_sightings": int(real_sightings),
        "wrong_associations": int(wrong),
        "split_sightings": int(split),
        "unpublished_sightings": int(unpublished),
        # Share of published real sightings that ended up in the wrong map cone.
        "incorrect_association_rate": float((wrong + split) / max(1, real_sightings - unpublished)),
        # RMSE = root mean square error: one number for the typical position error.
        "position_rmse_m": float(np.sqrt(np.mean(np.square(errs)))) if errs else float("nan"),
        "position_max_m": float(np.max(errs)) if errs else float("nan"),
    }
    return (metrics, labels) if return_labels else metrics
