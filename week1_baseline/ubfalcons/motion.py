"""Continuous-turn-rate, constant-speed 2D dead-reckoning and Jacobians."""
import numpy as np
from .frames import rotation, wrap

def step(pose, speed, yaw_rate, dt):
    """Exact circular arc for piecewise-constant v and omega, includes stationary."""
    p = np.array(pose, dtype=float, copy=True)
    if dt <= 0:
        raise ValueError('dt must be positive')
    angle = yaw_rate * dt
    if abs(yaw_rate) < 1.e-7:
        forward, left = speed * dt, 0.
    else:
        forward = speed * np.sin(angle) / yaw_rate
        left = speed * (1. - np.cos(angle)) / yaw_rate
    p[:2] += rotation(p[2]) @ np.array([forward, left])
    p[2] = float(wrap(p[2] + angle))
    return p

def jacobians(pose, speed, yaw_rate, dt):
    """F = d(f)/d(pose), G = d(f)/d([v,omega]); G numerical central diff."""
    new = step(pose, speed, yaw_rate, dt)
    delta = new[:2] - np.asarray(pose[:2])
    F = np.eye(3)
    F[0, 2] = -delta[1]
    F[1, 2] = delta[0]
    G = np.zeros((3, 2))
    eps = 1.e-5
    for j in range(2):
        u1, u2 = np.array([speed, yaw_rate], float), np.array([speed, yaw_rate], float)
        u1[j] += eps
        u2[j] -= eps
        d = step(pose, *u1, dt) - step(pose, *u2, dt)
        d[2] = wrap(d[2])
        G[:, j] = d / (2 * eps)
    return F, G

def integrate(controls, pose=(0., 0., 0.)):
    states = [np.asarray(pose, float)]
    for speed, yaw_rate, dt in controls:
        states.append(step(states[-1], speed, yaw_rate, dt))
    return np.asarray(states)
