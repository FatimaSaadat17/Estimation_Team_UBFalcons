"""Deterministic synthetic stadium track and *separate* noisy control/cone measurements.
Only the evaluator/generator sees simulation truth. Estimators never receive it.
"""
import numpy as np
import pandas as pd
from .frames import world_to_local, cartesian_to_polar, wrap
from .motion import integrate

def controls(dt=.2):
    """Two 32m straights and two 180-degree turns of ~9m radius."""
    corner_w = np.pi / (35 * dt)
    schedules = [(40, 4., 0.), (35, 4., corner_w),
                 (40, 4., 0.), (35, 4., corner_w)]
    return np.array([(v, w, dt) for count, v, w in schedules for _ in range(count)])

def track_and_truth():
    u = controls()
    true_poses = integrate(u)
    traveled = np.r_[0, np.cumsum(u[:, 0]*u[:, 2])]
    chosen = []
    for target in np.arange(3., traveled[-1] - 1., 5.1):
        chosen.append(int(np.argmin(abs(traveled-target))))
    rows = []
    for idx in dict.fromkeys(chosen):
        p = true_poses[idx]
        normal = np.array([-np.sin(p[2]), np.cos(p[2])])
        for color, sign in [('blue', 1), ('yellow', -1)]:
            loc = p[:2] + sign*2.25*normal
            rows.append({'cone_id': f'{color[0]}{idx:03}', 'color':color,
                         'x': float(loc[0]), 'y':float(loc[1])})
    return u, true_poses, pd.DataFrame(rows)

def generate(seed=42, label='base', speed_noise=.13, turn_noise=.012,
             speed_bias=.075, turn_bias=.008, range_noise=.16,
             bearing_noise=np.deg2rad(1.5), detect_prob=.85):
    rng = np.random.default_rng(seed)
    u, true, cones = track_and_truth()
    t = np.r_[0., np.cumsum(u[:, 2])]
    truth = pd.DataFrame({'step':np.arange(len(true)), 'time_s':t,
                          'x':true[:,0], 'y':true[:,1], 'yaw_rad':true[:,2]})
    ud = np.array(u, copy=True)
    ud[:,0] += speed_bias + rng.normal(0., speed_noise, len(ud))
    ud[:,1] += turn_bias + rng.normal(0., turn_noise, len(ud))
    odo = pd.DataFrame({'step':np.arange(1,len(true)), 'time_s':t[1:],
                        'v_mps':ud[:,0], 'yaw_rate_rps':ud[:,1], 'dt_s':ud[:,2]})
    measurements = []
    for k in range(1,len(true)):
        for cone in cones.itertuples(index=False):
            relative = world_to_local([cone.x, cone.y], true[k])
            r,b = cartesian_to_polar(relative)
            if .8 <= r <= 16. and abs(b) <= np.deg2rad(95.) and rng.random() <= detect_prob:
                nr = max(.1, r + rng.normal(0., range_noise))
                nb = float(wrap(b + rng.normal(0., bearing_noise)))
                measurements.append({'step':k,'cone_id_eval_only':cone.cone_id,
                     'color':cone.color,'range_m':nr,'bearing_rad':nb})
    obs = pd.DataFrame(measurements, columns=['step','cone_id_eval_only','color','range_m','bearing_rad'])
    return {'label':label,'truth':truth,'odom':odo,'cones':cones,'observations':obs}
