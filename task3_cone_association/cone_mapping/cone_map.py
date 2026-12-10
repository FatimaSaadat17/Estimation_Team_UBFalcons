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
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment

from .interfaces import MapCone, PoseEstimate, ConeObservation

CHI2_2DOF_99 = 9.21     # 99 % gate for a 2-D Gaussian
_BIG = 1e9


@dataclass
class MapperConfig:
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
        if self.association == "nn":
            return "A: nearest neighbour"
        return "C: GNN + map management" if (self.merge or self.min_hits > 1) else "B: GNN Mahalanobis"


def method_a():
    """Week 1 rule (baseline)."""
    return MapperConfig(association="nn", gate_m=0.9)


def method_b():
    return MapperConfig(association="gnn")


def method_c():
    # Settings chosen by the sweep in scripts/run_task3.py (results/parameter_sweep.csv).
    return MapperConfig(association="gnn", min_hits=3, tentative_timeout=20, merge=True)


def sighting_in_map(pose: PoseEstimate, obs: ConeObservation, R: np.ndarray):
    """World position of a sighting and its 2x2 covariance.

    p = [x + r cos(yaw+b), y + r sin(yaw+b)]
    cov = Jz R Jz^T + Jp P Jp^T  (sensor noise + pose uncertainty)
    """
    r, b = obs.range_m, obs.bearing_rad
    a = pose.yaw + b
    c, s = np.cos(a), np.sin(a)
    p = np.array([pose.x + r * c, pose.y + r * s])
    Jz = np.array([[c, -r * s], [s, r * c]])
    Jp = np.array([[1.0, 0.0, -r * s], [0.0, 1.0, r * c]])
    C = Jz @ R @ Jz.T + Jp @ pose.cov @ Jp.T
    return p, C


def _floor_cov(S, min_std):
    w, V = np.linalg.eigh((S + S.T) / 2)
    w = np.maximum(w, min_std ** 2)
    return V @ np.diag(w) @ V.T


class ConeMapper:
    def __init__(self, config: MapperConfig | None = None):
        self.cfg = config or method_b()
        self.R = np.diag([self.cfg.range_std ** 2, self.cfg.bearing_std ** 2])
        self.cones: list[MapCone] = []
        self._next_id = 0
        self._covisible: dict[int, set] = {}   # cone id -> ids seen in the same scan
        self.merged_into: dict[int, int] = {}  # removed id -> surviving id
        self.removed: set = set()              # tentative cones dropped as spurious
        self.log = []                          # (step, truth_id, cone_id, created_new)
        self.history = []                      # (step, n_confirmed, n_total)

    # ------------------------------------------------------------------ public
    def confirmed(self):
        return [c for c in self.cones if c.confirmed]

    def resolve(self, cone_id):
        """Follow merges: id of the cone that now holds this cone's sightings."""
        while cone_id in self.merged_into:
            cone_id = self.merged_into[cone_id]
        return cone_id

    def update(self, pose: PoseEstimate, observations: list):
        """Add one scan. Returns the list of cone ids each sighting went to."""
        step = pose.step
        sightings = [sighting_in_map(pose, o, self.R) for o in observations]
        if self.cfg.association == "nn":
            pairs = self._associate_nn(sightings, observations)
        else:
            pairs = self._associate_gnn(sightings, observations)

        touched, out = [], []
        for i, (p, C) in enumerate(sightings):
            j = pairs.get(i)
            if j is None:
                cone = self._new_cone(p, C, observations[i].colour, step)
                created = True
            else:
                cone = self.cones[j]
                self._fuse(cone, p, C, step)
                created = False
            touched.append(cone.id)
            out.append(cone.id)
            self.log.append((step, observations[i].truth_id, cone.id, created))

        for cid in touched:
            self._covisible.setdefault(cid, set()).update(t for t in touched if t != cid)
        if self.cfg.merge:
            self._merge_duplicates(set(touched))
        if self.cfg.tentative_timeout:
            self._drop_stale_tentative(step)
        self.history.append((step, len(self.confirmed()), len(self.cones)))
        return out

    # ------------------------------------------------------------- association
    def _associate_nn(self, sightings, observations):
        """Week 1 rule: closest same-colour pairs inside a fixed distance, one-to-one."""
        cand = []
        for i, (p, _C) in enumerate(sightings):
            for j, cone in enumerate(self.cones):
                if cone.colour != observations[i].colour:
                    continue
                d = float(np.linalg.norm(p - cone.pos))
                if d <= self.cfg.gate_m:
                    cand.append((d, i, j))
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
            return {}
        if m == 0:
            return {}
        cost = np.full((n, m + n), _BIG)
        for i, (p, C) in enumerate(sightings):
            for j, cone in enumerate(self.cones):
                if cone.colour != observations[i].colour:
                    continue
                d = p - cone.pos
                if d @ d > 25.0:        # quick reject: >5 m apart can never pass the gate here
                    continue
                S = C + cone.cov
                d2 = float(d @ np.linalg.solve(S, d))
                if d2 < self.cfg.gate_chi2:
                    cost[i, j] = d2
            cost[i, m + i] = self.cfg.gate_chi2      # "this is a new cone" option
        rows, cols = linear_sum_assignment(cost)
        return {int(i): int(j) for i, j in zip(rows, cols) if j < m and cost[i, j] < _BIG}

    # ----------------------------------------------------------------- updates
    def _new_cone(self, p, C, colour, step):
        cone = MapCone(self._next_id, float(p[0]), float(p[1]), colour,
                       _floor_cov(C, self.cfg.min_cone_std), 1, step, step,
                       confirmed=self.cfg.min_hits <= 1)
        self._next_id += 1
        self.cones.append(cone)
        return cone

    def _fuse(self, cone, p, C, step):
        if self.cfg.association == "nn":
            k = cone.n_obs
            cone.x = (cone.x * k + p[0]) / (k + 1)
            cone.y = (cone.y * k + p[1]) / (k + 1)
        else:
            S = cone.cov + C
            K = cone.cov @ np.linalg.inv(S)
            new = cone.pos + K @ (p - cone.pos)
            cone.x, cone.y = float(new[0]), float(new[1])
            cone.cov = _floor_cov((np.eye(2) - K) @ cone.cov, self.cfg.min_cone_std)
        cone.n_obs += 1
        cone.last_step = step
        if cone.n_obs >= self.cfg.min_hits:
            cone.confirmed = True

    def _merge_duplicates(self, touched):
        """Merge two same-colour cones that are statistically the same place,
        unless they were ever seen in the same scan (then they are really two cones)."""
        changed = True
        while changed:
            changed = False
            by_id = {c.id: c for c in self.cones}
            for a_id in sorted(touched):
                a = by_id.get(a_id)
                if a is None:
                    continue
                for b in self.cones:
                    if b.id == a.id or b.colour != a.colour:
                        continue
                    if b.id in self._covisible.get(a.id, ()):
                        continue
                    d = a.pos - b.pos
                    if d @ d > self.cfg.merge_max_m ** 2:
                        continue
                    S = a.cov + b.cov
                    if float(d @ np.linalg.solve(S, d)) >= self.cfg.merge_chi2:
                        continue
                    keep, drop = (a, b) if a.id < b.id else (b, a)
                    self._absorb(keep, drop)
                    touched.discard(drop.id)
                    touched.add(keep.id)
                    changed = True
                    break
                if changed:
                    break

    def _absorb(self, keep, drop):
        Ia, Ib = np.linalg.inv(keep.cov), np.linalg.inv(drop.cov)
        cov = np.linalg.inv(Ia + Ib)
        pos = cov @ (Ia @ keep.pos + Ib @ drop.pos)
        keep.x, keep.y = float(pos[0]), float(pos[1])
        keep.cov = _floor_cov(cov, self.cfg.min_cone_std)
        keep.n_obs += drop.n_obs
        keep.first_step = min(keep.first_step, drop.first_step)
        keep.last_step = max(keep.last_step, drop.last_step)
        keep.confirmed = keep.confirmed or drop.confirmed or keep.n_obs >= self.cfg.min_hits
        self._covisible.setdefault(keep.id, set()).update(self._covisible.pop(drop.id, set()))
        for s in self._covisible.values():
            if drop.id in s:
                s.discard(drop.id)
                s.add(keep.id)
        self._covisible[keep.id].discard(keep.id)
        self.merged_into[drop.id] = keep.id
        self.cones = [c for c in self.cones if c.id != drop.id]

    def _drop_stale_tentative(self, step):
        keep = []
        for c in self.cones:
            if not c.confirmed and step - c.last_step > self.cfg.tentative_timeout:
                self.removed.add(c.id)
                self._covisible.pop(c.id, None)
                continue
            keep.append(c)
        self.cones = keep
