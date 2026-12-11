"""Cone association and map building (Task 3).

One ``ConeMapper`` class, configured by ``MapperConfig``. The three methods
compared in this task are just three configurations:

  A  "nn"        Nearest neighbour (the Week 1 rule): colour must match,
                 straight-line distance below a fixed gate, closest pairs
                 first, one-to-one per scan, position = running mean.
  B  "gnn"       Global nearest neighbour with Mahalanobis gating: every
                 sighting gets an uncertainty ellipse (sensor noise + pose
                 uncertainty), the gate is a statistical test instead of a
                 fixed distance, all sightings in a scan are assigned
                 together (Hungarian algorithm), and positions are fused
                 with a Kalman-style weighted update.
  C  "gnn+mgmt"  B plus tightened map management: a cone must be seen
                 ``min_hits`` times before it is published (filters one-off
                 false detections), unconfirmed cones that are not seen
                 again are dropped, and duplicates of the same cone are
                 merged unless the two were ever seen in the same scan.

The mapper never sees ground truth. ``ConeObservation.truth_id`` is only
copied into the association log so the evaluation can score it afterwards.
"""
# -----------------------------------------------------------------------------
# HOW ONE SCAN IS PROCESSED (ConeMapper.update)
#
#   1. Convert every sighting (range, bearing in the car frame) into a map
#      position, plus an uncertainty ellipse            -> sighting_in_map()
#   2. Decide which sighting belongs to which existing map cone
#        method A: _associate_nn()      method B/C: _associate_gnn()
#   3. Matched sighting   -> refine that cone's position  -> _fuse()
#      Unmatched sighting -> start a new cone             -> _new_cone()
#   4. Method C only: merge duplicates (_merge_duplicates) and drop
#      unconfirmed cones that were never seen again (_drop_stale_tentative)
#
# KEY WORDS
#   sighting    = one detection of one cone in one scan
#   scan        = all detections from one camera/LiDAR frame
#   covariance  = a 2x2 matrix describing an uncertainty ellipse (in m^2):
#                 bigger numbers = less sure where the point really is
#   gate        = the "close enough to be the same cone" test
#   Mahalanobis distance = distance measured in units of uncertainty:
#                 1 m apart is "far" if both positions are known to 5 cm,
#                 but "near" if they are only known to 1 m
# -----------------------------------------------------------------------------
from dataclasses import dataclass
import numpy as np
# Hungarian algorithm: finds the cheapest one-to-one pairing in a cost table.
from scipy.optimize import linear_sum_assignment

from .interfaces import MapCone, PoseEstimate, ConeObservation

# For a 2-D position, a squared Mahalanobis distance below 9.21 happens 99 % of
# the time when the sighting really is the same cone. Above it, we treat the
# sighting as a different cone.
CHI2_2DOF_99 = 9.21     # 99 % gate for a 2-D Gaussian
# A cost so large it means "this pairing is not allowed".
_BIG = 1e9


@dataclass
class MapperConfig:
    """All the knobs of the mapper. Methods A, B and C are just different settings."""
    association: str = "gnn"          # "nn" or "gnn"
    gate_m: float = 0.9               # nn: fixed distance gate (Week 1 value)
    gate_chi2: float = CHI2_2DOF_99   # gnn: Mahalanobis gate
    range_std: float = 0.16           # sensor model used for sighting covariance
    bearing_std: float = np.deg2rad(1.5)
    min_cone_std: float = 0.10        # floor on a cone's position std (pose errors are correlated over time)
    min_hits: int = 1                 # sightings needed before a cone is published
    tentative_timeout: int = 0        # drop an unconfirmed cone if unseen for this many steps (0 = never)
    merge: bool = False               # merge duplicate cones
    merge_max_m: float = 1.0          # never merge cones further apart than this
    merge_chi2: float = CHI2_2DOF_99

    @property
    def name(self):
        # Human-readable label used in tables and figure legends.
        if self.association == "nn":
            return "A: nearest neighbour"
        return "C: GNN + map management" if (self.merge or self.min_hits > 1) else "B: GNN Mahalanobis"


# -----------------------------------------------------------------------------
# The three methods compared in Task 3 (ready-made configurations)
# -----------------------------------------------------------------------------
def method_a():
    """Week 1 rule (baseline)."""
    return MapperConfig(association="nn", gate_m=0.9)


def method_b():
    # Statistical matching only: every sighting is published immediately.
    return MapperConfig(association="gnn")


def method_c():
    # Method B + publish only after 3 sightings + drop unconfirmed cones not seen
    # for 20 steps (4 s at 5 Hz) + merge duplicates.
    # Settings chosen by the sweep in scripts/run_task3.py (results/parameter_sweep.csv).
    return MapperConfig(association="gnn", min_hits=3, tentative_timeout=20, merge=True)


# -----------------------------------------------------------------------------
# Step 1: where is this sighting on the map, and how sure are we?
# -----------------------------------------------------------------------------
def sighting_in_map(pose: PoseEstimate, obs: ConeObservation, R: np.ndarray):
    """World position of a sighting and its 2x2 covariance.

    p = [x + r cos(yaw+b), y + r sin(yaw+b)]
    cov = Jz R Jz^T + Jp P Jp^T  (sensor noise + pose uncertainty)
    """
    r, b = obs.range_m, obs.bearing_rad
    # Direction of the cone in the map frame = car heading + bearing seen by the sensor.
    a = pose.yaw + b
    c, s = np.cos(a), np.sin(a)
    # Walk r metres from the car in that direction.
    p = np.array([pose.x + r * c, pose.y + r * s])
    # How the map position moves if range/bearing are slightly wrong (Jz) ...
    Jz = np.array([[c, -r * s], [s, r * c]])
    # ... and if the car's x, y or yaw are slightly wrong (Jp).
    Jp = np.array([[1.0, 0.0, -r * s], [0.0, 1.0, r * c]])
    # Total uncertainty = sensor noise pushed into map coordinates
    #                   + pose uncertainty pushed into map coordinates.
    # Note the r factors: a 1 degree bearing (or yaw) error moves a cone 15 m
    # away much more than one 3 m away, so far sightings get bigger ellipses.
    C = Jz @ R @ Jz.T + Jp @ pose.cov @ Jp.T
    return p, C


def _floor_cov(S, min_std):
    """Make sure an uncertainty ellipse is never smaller than min_std in any direction.

    Without this floor, fusing hundreds of sightings would make a cone look
    "known to the millimetre", but every sighting shares the same slowly
    drifting pose error, so that confidence would be fake and later sightings
    would wrongly fail the gate (creating duplicates).
    """
    # Split the ellipse into its axes (eigenvalues = squared axis lengths) ...
    w, V = np.linalg.eigh((S + S.T) / 2)
    # ... raise any axis that is too short ...
    w = np.maximum(w, min_std ** 2)
    # ... and put the ellipse back together.
    return V @ np.diag(w) @ V.T


# -----------------------------------------------------------------------------
# The mapper
# -----------------------------------------------------------------------------
class ConeMapper:
    """Builds the cone map one scan at a time. Call update() once per scan."""

    def __init__(self, config: MapperConfig | None = None):
        self.cfg = config or method_b()
        # Sensor noise as a covariance: [range variance, bearing variance].
        self.R = np.diag([self.cfg.range_std ** 2, self.cfg.bearing_std ** 2])
        self.cones: list[MapCone] = []         # the map (published + tentative cones)
        self._next_id = 0                      # id given to the next new cone
        self._covisible: dict[int, set] = {}   # cone id -> ids seen in the same scan
        self.merged_into: dict[int, int] = {}  # removed id -> surviving id
        self.removed: set = set()              # tentative cones dropped as spurious
        # Bookkeeping for evaluation and plots only (never used to make decisions):
        self.log = []                          # (step, truth_id, cone_id, created_new)
        self.history = []                      # (step, n_confirmed, n_total)

    # ------------------------------------------------------------------ public
    def confirmed(self):
        # The cones that are actually published to Planning.
        return [c for c in self.cones if c.confirmed]

    def resolve(self, cone_id):
        """Follow merges: id of the cone that now holds this cone's sightings."""
        # A cone can be merged into another, which can itself be merged later,
        # so keep following the chain until we reach a cone that still exists.
        while cone_id in self.merged_into:
            cone_id = self.merged_into[cone_id]
        return cone_id

    def update(self, pose: PoseEstimate, observations: list):
        """Add one scan. Returns the list of cone ids each sighting went to."""
        step = pose.step
        # Step 1: every sighting -> (map position, uncertainty ellipse).
        sightings = [sighting_in_map(pose, o, self.R) for o in observations]

        # Step 2: decide the matches. 'pairs' maps sighting index -> index in self.cones.
        # A sighting missing from 'pairs' did not match anything.
        if self.cfg.association == "nn":
            pairs = self._associate_nn(sightings, observations)
        else:
            pairs = self._associate_gnn(sightings, observations)

        # Step 3: apply the decisions.
        touched, out = [], []          # touched = every cone seen in this scan
        for i, (p, C) in enumerate(sightings):
            j = pairs.get(i)
            if j is None:
                # No match: this is (probably) a cone we have not seen before.
                cone = self._new_cone(p, C, observations[i].colour, step)
                created = True
            else:
                # Match: improve that cone's position with the new sighting.
                cone = self.cones[j]
                self._fuse(cone, p, C, step)
                created = False
            touched.append(cone.id)
            out.append(cone.id)
            # truth_id is copied for scoring only. The decisions above never read it.
            self.log.append((step, observations[i].truth_id, cone.id, created))

        # Remember which cones were seen together in this scan. Two cones seen in
        # the same scan are definitely two different cones, so they must never be
        # merged later (see _merge_duplicates).
        for cid in touched:
            self._covisible.setdefault(cid, set()).update(t for t in touched if t != cid)

        # Step 4 (method C): tidy the map.
        if self.cfg.merge:
            self._merge_duplicates(set(touched))
        if self.cfg.tentative_timeout:
            self._drop_stale_tentative(step)

        # Record map size over time (used for the stability figure).
        self.history.append((step, len(self.confirmed()), len(self.cones)))
        return out

    # ------------------------------------------------------------- association
    def _associate_nn(self, sightings, observations):
        """Week 1 rule: closest same-colour pairs inside a fixed distance, one-to-one."""
        # List every allowed (distance, sighting, cone) pair.
        cand = []
        for i, (p, _C) in enumerate(sightings):
            for j, cone in enumerate(self.cones):
                if cone.colour != observations[i].colour:
                    continue                       # different colour: never the same cone
                d = float(np.linalg.norm(p - cone.pos))
                if d <= self.cfg.gate_m:
                    cand.append((d, i, j))         # close enough to be a candidate
        # Greedy: accept the closest pair first, then the next closest, ...
        # skipping any sighting or cone that has already been used in this scan.
        used_i, used_j, pairs = set(), set(), {}
        for _d, i, j in sorted(cand):
            if i in used_i or j in used_j:
                continue
            pairs[i] = j
            used_i.add(i)
            used_j.add(j)
        return pairs

    def _associate_gnn(self, sightings, observations):
        """All sightings of a scan assigned together, cost = Mahalanobis distance^2."""
        n, m = len(sightings), len(self.cones)
        if n == 0:
            return {}                     # nothing seen
        if m == 0:
            return {}                     # empty map: every sighting will be a new cone

        # Build a cost table with one row per sighting and two blocks of columns:
        #   columns 0 .. m-1    : "sighting i is existing cone j"
        #                         cost = squared Mahalanobis distance (BIG if not allowed)
        #   columns m .. m+n-1  : "sighting i is a NEW cone"
        #                         only the diagonal entry (m + i) is allowed, cost = gate
        # The Hungarian algorithm then picks the pairing with the smallest total cost.
        # Because "new cone" costs exactly the gate value, a sighting is only matched
        # to an existing cone if that match is cheaper than the gate.
        cost = np.full((n, m + n), _BIG)
        for i, (p, C) in enumerate(sightings):
            for j, cone in enumerate(self.cones):
                if cone.colour != observations[i].colour:
                    continue
                d = p - cone.pos
                if d @ d > 25.0:        # quick reject: >5 m apart can never pass the gate here
                    continue
                # Combined uncertainty of "where the sighting is" and "where the cone is".
                S = C + cone.cov
                # Squared Mahalanobis distance = d^T S^-1 d  (distance in units of uncertainty).
                d2 = float(d @ np.linalg.solve(S, d))
                if d2 < self.cfg.gate_chi2:
                    cost[i, j] = d2
            cost[i, m + i] = self.cfg.gate_chi2      # "this is a new cone" option
        rows, cols = linear_sum_assignment(cost)
        # Keep only real matches (columns < m) that were allowed (cost < BIG).
        return {int(i): int(j) for i, j in zip(rows, cols) if j < m and cost[i, j] < _BIG}

    # ----------------------------------------------------------------- updates
    def _new_cone(self, p, C, colour, step):
        # A new cone starts at the sighting's position with the sighting's uncertainty.
        # With min_hits = 1 (methods A, B) it is published straight away;
        # with min_hits = 3 (method C) it stays tentative until seen 3 times.
        cone = MapCone(self._next_id, float(p[0]), float(p[1]), colour,
                       _floor_cov(C, self.cfg.min_cone_std), 1, step, step,
                       confirmed=self.cfg.min_hits <= 1)
        self._next_id += 1
        self.cones.append(cone)
        return cone

    def _fuse(self, cone, p, C, step):
        """Improve a cone's position using one more sighting of it."""
        if self.cfg.association == "nn":
            # Method A: plain running average, every sighting counts equally.
            k = cone.n_obs
            cone.x = (cone.x * k + p[0]) / (k + 1)
            cone.y = (cone.y * k + p[1]) / (k + 1)
        else:
            # Methods B/C: Kalman-style weighted average.
            # K ("gain") says how far to move towards the new sighting:
            # close to 1 if the cone is uncertain and the sighting precise,
            # close to 0 if the cone is already well known and the sighting is vague.
            S = cone.cov + C
            K = cone.cov @ np.linalg.inv(S)
            new = cone.pos + K @ (p - cone.pos)
            cone.x, cone.y = float(new[0]), float(new[1])
            # Each sighting makes us more certain, down to the floor.
            cone.cov = _floor_cov((np.eye(2) - K) @ cone.cov, self.cfg.min_cone_std)
        cone.n_obs += 1
        cone.last_step = step
        # Seen enough times -> publish it.
        if cone.n_obs >= self.cfg.min_hits:
            cone.confirmed = True

    def _merge_duplicates(self, touched):
        """Merge two same-colour cones that are statistically the same place,
        unless they were ever seen in the same scan (then they are really two cones)."""
        # Only cones touched in this scan are checked against the rest of the map.
        # After each merge the map has changed, so start the search again
        # until a full pass makes no merge.
        changed = True
        while changed:
            changed = False
            by_id = {c.id: c for c in self.cones}
            for a_id in sorted(touched):
                a = by_id.get(a_id)
                if a is None:
                    continue                       # already merged away
                for b in self.cones:
                    if b.id == a.id or b.colour != a.colour:
                        continue                   # itself, or a different colour
                    if b.id in self._covisible.get(a.id, ()):
                        continue                   # seen together once -> really two cones
                    d = a.pos - b.pos
                    if d @ d > self.cfg.merge_max_m ** 2:
                        continue                   # more than 1 m apart -> never merge
                    S = a.cov + b.cov
                    if float(d @ np.linalg.solve(S, d)) >= self.cfg.merge_chi2:
                        continue                   # statistically different places
                    # Same cone twice: keep the older entry (smaller id) so ids stay stable.
                    keep, drop = (a, b) if a.id < b.id else (b, a)
                    self._absorb(keep, drop)
                    touched.discard(drop.id)
                    touched.add(keep.id)
                    changed = True
                    break
                if changed:
                    break

    def _absorb(self, keep, drop):
        """Combine cone 'drop' into cone 'keep', then delete 'drop'."""
        # Weighted average of the two positions, each weighted by how certain it is
        # (inverse covariance = "information": more certain -> bigger weight).
        Ia, Ib = np.linalg.inv(keep.cov), np.linalg.inv(drop.cov)
        cov = np.linalg.inv(Ia + Ib)
        pos = cov @ (Ia @ keep.pos + Ib @ drop.pos)
        keep.x, keep.y = float(pos[0]), float(pos[1])
        keep.cov = _floor_cov(cov, self.cfg.min_cone_std)
        # Add up the history of both entries.
        keep.n_obs += drop.n_obs
        keep.first_step = min(keep.first_step, drop.first_step)
        keep.last_step = max(keep.last_step, drop.last_step)
        keep.confirmed = keep.confirmed or drop.confirmed or keep.n_obs >= self.cfg.min_hits
        # Everything 'drop' was seen together with now counts for 'keep', and any
        # cone that listed 'drop' as co-visible now lists 'keep' instead.
        self._covisible.setdefault(keep.id, set()).update(self._covisible.pop(drop.id, set()))
        for s in self._covisible.values():
            if drop.id in s:
                s.discard(drop.id)
                s.add(keep.id)
        self._covisible[keep.id].discard(keep.id)
        # Remember where 'drop' went (so the evaluation can follow old ids) and remove it.
        self.merged_into[drop.id] = keep.id
        self.cones = [c for c in self.cones if c.id != drop.id]

    def _drop_stale_tentative(self, step):
        """Delete unpublished cones that have not been seen for a while.

        A real cone is usually seen again within a few scans; a false detection
        (glare, a person, a reflection) usually is not. Published cones are never
        deleted here, so a missed detection cannot remove a real cone from the map.
        """
        keep = []
        for c in self.cones:
            if not c.confirmed and step - c.last_step > self.cfg.tentative_timeout:
                self.removed.add(c.id)
                self._covisible.pop(c.id, None)
                continue
            keep.append(c)
        self.cones = keep
