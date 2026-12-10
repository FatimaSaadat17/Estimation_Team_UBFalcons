"""Evaluation functions; simulator-only truth does not reach estimator code."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from .frames import wrap
from .motion import integrate
from .ekf_slam import EKFSLAM
from .mapping import ConeMap

def metrics(estimates, truth):
    est = np.asarray(estimates)
    gt = np.asarray(truth)
    pos = np.linalg.norm(est[:,:2] - gt[:,:2],axis=1)
    yaw = np.abs(np.rad2deg(wrap(est[:,2] - gt[:,2])))
    return {'position_rmse_m':float(np.sqrt(np.mean(pos**2))),
            'position_mean_m':float(np.mean(pos)),
            'position_max_m':float(np.max(pos)),
            'final_position_error_m':float(pos[-1]),
            'heading_mae_deg':float(np.mean(yaw)),
            'heading_max_deg':float(np.max(yaw))}

def map_metrics(landmarks, ground_cones):
    """Color-matched optimal pairs evaluated against simulator truth, never for estimation."""
    matches = []
    extras, missing = 0, 0
    for color in sorted(ground_cones.color.unique()):
        gt = ground_cones[ground_cones.color == color][['x','y']].to_numpy()
        est = np.asarray([[x,y] for x,y,c in landmarks if c == color], dtype=float).reshape(-1,2)
        if not len(est):
            missing += len(gt)
            continue
        if not len(gt):
            extras += len(est)
            continue
        d = np.linalg.norm(est[:,None,:] - gt[None,:,:], axis=2)
        rows,cols = linear_sum_assignment(d)
        matches.extend(d[rows,cols].tolist())
        extras += len(est)-len(rows)
        missing += len(gt)-len(cols)
    return {'mapped_cones':len(landmarks), 'true_cones':len(ground_cones),
            'assigned_mean_distance_m':float(np.mean(matches)) if matches else None,
            'assigned_rmse_distance_m':float(np.sqrt(np.mean(np.square(matches)))) if matches else None,
            'unmatched_estimates':int(extras), 'unmatched_ground_truth':int(missing)}

def run_estimators(dataset):
    odom = dataset['odom']
    truth = dataset['truth'][['x','y','yaw_rad']].to_numpy()
    obs_by_step = {int(k):v[['range_m','bearing_rad','color']].itertuples(index=False,name=None)
                   for k,v in dataset['observations'].groupby('step')}
    # When step has no observations, simply perform prediction (no truth fallback).
    control = odom[['v_mps','yaw_rate_rps','dt_s']].to_numpy()
    dead_reckoning = integrate(control)
    est = EKFSLAM()
    history = [est.x[:3].copy()]
    for k,(v,w,dt) in enumerate(control, start=1):
        est.predict(v,w,dt)
        est.observe(list(obs_by_step.get(k, [])))
        history.append(est.x[:3].copy())
    slam = np.array(history)
    out = pd.DataFrame({'step':np.arange(len(truth)), 'time_s':dataset['truth'].time_s,
                        'true_x':truth[:,0], 'true_y':truth[:,1], 'true_yaw':truth[:,2],
                        'dr_x':dead_reckoning[:,0], 'dr_y':dead_reckoning[:,1], 'dr_yaw':dead_reckoning[:,2],
                        'slam_x':slam[:,0], 'slam_y':slam[:,1], 'slam_yaw':slam[:,2],
                        'dr_pos_error_m':np.linalg.norm(dead_reckoning[:,:2]-truth[:,:2],axis=1),
                        'slam_pos_error_m':np.linalg.norm(slam[:,:2]-truth[:,:2],axis=1),
                        'dr_heading_error_deg':abs(np.rad2deg(wrap(dead_reckoning[:,2]-truth[:,2]))),
                        'slam_heading_error_deg':abs(np.rad2deg(wrap(slam[:,2]-truth[:,2])))})
    # A simple Task-3 map evaluated on exactly the same observations, using estimated DR pose.
    cone_map = ConeMap(gating_m=.85)
    obs_by_step2 = {int(k):list(v[['range_m','bearing_rad','color']].itertuples(index=False,name=None))
                   for k,v in dataset['observations'].groupby('step')}
    for k in range(1,len(dead_reckoning)):
        cone_map.update_scan(dead_reckoning[k], obs_by_step2.get(k, []))
    return out, est, cone_map, {
        'dead_reckoning':metrics(dead_reckoning,truth),
        'ekf_slam':metrics(slam,truth),
        'ekf_slam_map':map_metrics(est.landmarks(),dataset['cones']),
        'simple_map':map_metrics([(c.x,c.y,c.color) for c in cone_map.cones],dataset['cones']),
        'observations':len(dataset['observations']),
        'slam_updates':est.n_updates,
        'slam_new_landmarks':est.n_new}

def five_cone_demo():
    from .frames import world_to_local, cartesian_to_polar
    truth = [(8.,2.,'blue'),(8.,-2.,'yellow'),(14.,2.,'blue'),(14.,-2.,'yellow'),(20.,2.,'blue')]
    poses = [[0.,0.,0.],[2.,0.,0.],[4.,0.,0.],[6.,0.,0.]]
    cm = ConeMap(gating_m=.7)
    counts = []
    for k,pose in enumerate(poses):
        scan=[]
        for i,(x,y,color) in enumerate(truth):
            r,b = cartesian_to_polar(world_to_local([x,y],pose))
            # Tiny deterministic perturbation, stable across runs.
            r += .012*np.sin(k*2+i)
            b += np.deg2rad(.08)*np.cos(k*3+i)
            scan.append((r,b,color))
        counts.append(cm.update_scan(pose,scan))
    return cm, counts, truth

def association_failure_demo():
    """Same-space opposite color seen on separate scans -> naive merges; color-aware does not."""
    poses = [np.array([0.,0.,0.]),np.array([0.,0.,0.])]
    scans = [[(10.,0.,'blue')],[(10.16,0.,'yellow')]]
    baseline, aware = ConeMap(gating_m=.6,color_aware=False), ConeMap(gating_m=.6,color_aware=True)
    for p,s in zip(poses,scans):
        baseline.update_scan(p,s)
        aware.update_scan(p,s)
    return baseline,aware
