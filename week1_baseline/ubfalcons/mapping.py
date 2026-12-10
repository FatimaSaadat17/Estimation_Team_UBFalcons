"""Simple color-aware repeated-observation cone mapping (task 3)."""
from dataclasses import dataclass
import numpy as np
from .frames import local_to_world, polar_to_cartesian

@dataclass
class Cone:
    x: float
    y: float
    color: str
    count: int = 1

class ConeMap:
    def __init__(self, gating_m=0.9, color_aware=True):
        self.cones = []
        self.gating_m = float(gating_m)
        self.color_aware = color_aware
        self.matches = 0
        self.new = 0

    def update_scan(self, pose, observations):
        """observations iterable of (range_m,bearing_rad,color); no ground-truth IDs.
        One-to-one assignment within a scan avoids merging distinct same-frame cones.
        New scan cones are delayed until all matching existing cones is complete.
        """
        positions = []
        for r, b, color in observations:
            positions.append((local_to_world(polar_to_cartesian(r, b), pose), color))
        possible = []
        for i, (pos, color) in enumerate(positions):
            for j, cone in enumerate(self.cones):
                if self.color_aware and color != cone.color:
                    continue
                d = np.linalg.norm(pos - np.array([cone.x, cone.y]))
                if d <= self.gating_m:
                    possible.append((d, i, j))
        consumed_obs, consumed_cones = set(), set()
        for _distance, i, j in sorted(possible):
            if i in consumed_obs or j in consumed_cones:
                continue
            pos, _color = positions[i]
            cone = self.cones[j]
            # Equally noisy independent points -> incremental arithmetic mean.
            cone.x = (cone.x * cone.count + pos[0]) / (cone.count + 1)
            cone.y = (cone.y * cone.count + pos[1]) / (cone.count + 1)
            cone.count += 1
            consumed_obs.add(i)
            consumed_cones.add(j)
            self.matches += 1
        for i, (pos, color) in enumerate(positions):
            if i not in consumed_obs:
                self.cones.append(Cone(float(pos[0]), float(pos[1]), color))
                self.new += 1
        return len(self.cones)
