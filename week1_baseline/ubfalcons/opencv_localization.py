"""Independent off-the-shelf OpenCV 2D geometric pose localization benchmark.

Explicitly requires a pre-existing cone map containing simulator-truth positions.
No truth pose or observation ground-truth identity is used for prediction/association.
This is known-map localisation, not unknown-map SLAM.
"""
import numpy as np
from .frames import local_to_world,polar_to_cartesian,wrap
from .motion import step

def run_opencv_localizer(dataset, association_gate=1.8):
    import cv2  # externally maintained open-source OpenCV pose estimation
    landmarks=[(float(c.x),float(c.y),c.color) for c in dataset['cones'].itertuples(index=False)]
    by_step={int(i):list(g[['range_m','bearing_rad','color']].itertuples(index=False,name=None))
             for i,g in dataset['observations'].groupby('step')}
    x=np.zeros(3)
    history=[x.copy()]
    accepted_scans=0
    for k,(v,w,dt) in enumerate(dataset['odom'][['v_mps','yaw_rate_rps','dt_s']].to_numpy(),1):
        prior=step(x,v,w,dt)
        candidates=[]
        for i,(r,b,color) in enumerate(by_step.get(k,[])):
            local=polar_to_cartesian(r,b)
            projected=local_to_world(local,prior)
            for j,(mx,my,mcolor) in enumerate(landmarks):
                if color!=mcolor:continue
                d=np.linalg.norm(projected-np.array([mx,my]))
                if d<association_gate:candidates.append((d,i,j,local))
        used_obs,used_world=set(),set()
        local_pts,world_pts=[],[]
        for d,i,j,local in sorted(candidates,key=lambda row:row[0]):
            if i in used_obs or j in used_world:continue
            local_pts.append(local);world_pts.append(landmarks[j][:2])
            used_obs.add(i);used_world.add(j)
        x=prior
        if len(local_pts)>=3:
            src=np.asarray(local_pts,dtype=np.float32).reshape(-1,1,2)
            dst=np.asarray(world_pts,dtype=np.float32).reshape(-1,1,2)
            M,inliers=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,
                ransacReprojThreshold=.65,maxIters=1000,confidence=.99,refineIters=10)
            if M is not None and inliers is not None and inliers.sum()>=3:
                scale=float(np.linalg.norm(M[:,0]))
                pose=np.array([M[0,2],M[1,2],np.arctan2(M[1,0],M[0,0])])
                if (.78<scale<1.22 and np.linalg.norm(pose[:2]-prior[:2])<2.0
                     and abs(float(wrap(pose[2]-prior[2])))<.4):
                    x=pose
                    x[2]=float(wrap(x[2]))
                    accepted_scans+=1
        history.append(x.copy())
    return np.asarray(history), accepted_scans
