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
from collections import Counter, defaultdict
import numpy as np

FALSE_ID = "__false__"


def score_map(mapper, true_cones: dict, published_only: bool = True, return_labels: bool = False):
    """true_cones: {truth_id: (x, y, colour)}.

    Returns the metrics dict, or (metrics, labels) with labels = {map cone id:
    "correct" | "duplicate" | "false"} when return_labels is True.
    """
    cones = mapper.confirmed() if published_only else list(mapper.cones)
    live = {c.id: c for c in cones}

    members = defaultdict(list)          # map cone id -> truth ids of its sightings
    seen = Counter()
    for _step, tid, cid, _new in mapper.log:
        tid = tid if tid is not None else FALSE_ID
        if tid != FALSE_ID:
            seen[tid] += 1
        cid = mapper.resolve(cid)
        if cid in live:
            members[cid].append(tid)

    majority = {}
    for cid, tids in members.items():
        majority[cid] = Counter(tids).most_common(1)[0][0]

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

    duplicates = sum(1 for cid in members if majority[cid] != FALSE_ID and cid not in primary_ids)
    false_cones = sum(1 for cid in members if majority[cid] == FALSE_ID)
    wrong = split = correct = 0
    for cid, tids in members.items():
        maj = majority[cid]
        for t in tids:
            if t == FALSE_ID:
                continue
            if t != maj:
                wrong += 1
            elif cid in primary_ids:
                correct += 1
            else:
                split += 1
    real_sightings = sum(seen.values())
    unpublished = real_sightings - (wrong + split + correct)
    missed = sum(1 for t in seen if t not in primary)
    merged_cones = sum(1 for cid, tids in members.items()
                       if len({t for t in tids if t != FALSE_ID}) > 1)

    errs = []
    for t, cid in primary.items():
        if t in true_cones:
            tx, ty, _c = true_cones[t]
            errs.append(np.hypot(live[cid].x - tx, live[cid].y - ty))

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
        "incorrect_association_rate": float((wrong + split) / max(1, real_sightings - unpublished)),
        "position_rmse_m": float(np.sqrt(np.mean(np.square(errs)))) if errs else float("nan"),
        "position_max_m": float(np.max(errs)) if errs else float("nan"),
    }
    return (metrics, labels) if return_labels else metrics
