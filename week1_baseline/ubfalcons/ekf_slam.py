"""From-scratch color-aware 2D landmark EKF-SLAM.

State [x,y,yaw, landmark_0_x, landmark_0_y,...], complete joint covariance.
No simulator truth, landmark IDs or truth map are used for state updates.
"""
import numpy as np
from .frames import wrap
from .motion import step, jacobians

class EKFSLAM:
    def __init__(self, pose=(0., 0., 0.), sigma_speed=.14, sigma_yaw_rate=.017,
                 sigma_range=.16, sigma_bearing=np.deg2rad(1.5), nis_gate=16.0):
        self.x = np.array(pose, dtype=float)
        self.P = np.diag([.03**2, .03**2, np.deg2rad(.5)**2])
        self.colors = []
        self.Q = np.diag([sigma_range**2, sigma_bearing**2])
        self.sigma_speed = sigma_speed
        self.sigma_yaw_rate = sigma_yaw_rate
        self.nis_gate = nis_gate  # intentionally permissive for this synthetic scenario; tune on real logs
        self.n_updates = 0
        self.n_new = 0

    @property
    def n_landmarks(self):
        return len(self.colors)

    def predict(self, v, w, dt):
        F3, G = jacobians(self.x[:3], v, w, dt)
        n = len(self.x)
        F = np.eye(n)
        F[:3, :3] = F3
        self.x[:3] = step(self.x[:3], v, w, dt)
        Q_pose = G @ np.diag([self.sigma_speed**2, self.sigma_yaw_rate**2]) @ G.T
        Q_pose += np.diag([.000002, .000002, .0000005]) * dt
        self.P = F @ self.P @ F.T
        self.P[:3, :3] += Q_pose
        self.P = (self.P + self.P.T) / 2

    def innovation(self, landmark_index, z):
        j = 3 + 2 * landmark_index
        dx, dy = self.x[j:j+2] - self.x[:2]
        q = max(dx*dx + dy*dy, 1.e-12)
        r = np.sqrt(q)
        h = np.array([r, float(wrap(np.arctan2(dy, dx) - self.x[2]))])
        residual = np.array([z[0] - h[0], float(wrap(z[1] - h[1]))])
        H = np.zeros((2, len(self.x)))
        H[:, :3] = [[-dx/r, -dy/r, 0.], [dy/q, -dx/q, -1.]]
        H[:, j:j+2] = [[dx/r, dy/r], [-dy/q, dx/q]]
        S = H @ self.P @ H.T + self.Q
        nis = float(residual @ np.linalg.solve(S, residual))
        return nis, residual, H, S

    def add_landmark(self, z, color):
        r, b = z
        angle = self.x[2] + b
        c, s = np.cos(angle), np.sin(angle)
        position = self.x[:2] + r * np.array([c, s])
        Jx = np.array([[1.,0.,-r*s], [0.,1.,r*c]])
        Jz = np.array([[c, -r*s], [s, r*c]])
        p_cross = self.P[:, :3] @ Jx.T
        p_new = Jx @ self.P[:3, :3] @ Jx.T + Jz @ self.Q @ Jz.T
        old_n = len(self.x)
        P_aug = np.zeros((old_n + 2, old_n + 2))
        P_aug[:old_n, :old_n] = self.P
        P_aug[:old_n, old_n:] = p_cross
        P_aug[old_n:, :old_n] = p_cross.T
        P_aug[old_n:, old_n:] = p_new
        self.P = P_aug
        self.x = np.r_[self.x, position]
        self.colors.append(color)
        self.n_new += 1
        return self.n_landmarks - 1

    def observe(self, observations):
        """One scan of (range,bearing,color) without identity. Sequential gated EKF."""
        used = set()
        for r, bearing, color in observations:
            z = np.array([r, bearing])
            candidates = []
            for j, stored_color in enumerate(self.colors):
                if stored_color != color or j in used:
                    continue
                nis, residual, H, S = self.innovation(j, z)
                if nis < self.nis_gate:
                    candidates.append((nis, j, residual, H, S))
            if not candidates:
                j = self.add_landmark(z, color)
                used.add(j)
                continue
            _nis, j, residual, H, S = min(candidates, key=lambda o:o[0])
            used.add(j)
            K = np.linalg.solve(S, H @ self.P).T
            self.x += K @ residual
            self.x[2] = float(wrap(self.x[2]))
            I_KH = np.eye(len(self.x)) - K @ H
            # Joseph stabilized update keeps covariance symmetric and PSD.
            self.P = I_KH @ self.P @ I_KH.T + K @ self.Q @ K.T
            self.P = (self.P + self.P.T) / 2
            self.n_updates += 1

    def landmarks(self):
        return [(float(self.x[3+2*i]), float(self.x[4+2*i]), col)
                for i, col in enumerate(self.colors)]
