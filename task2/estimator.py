"""Fateen | Task 2. Standalone CSV replay, fixed scan/odometry alignment."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ubfalcons.motion import step, jacobians
from ubfalcons.frames import wrap

CFG = json.loads(Path(__file__).with_name('config.json').read_text())
HEADER = 'step t x y yaw cov_xx cov_xy cov_xyaw cov_yy cov_yyaw cov_yawyaw'.split()
OBS = 'step range_m bearing_rad color'.split()
ODO = 'step time_s v_mps yaw_rate_rps dt_s'.split()


class Filter:
    def __init__(self, profile='base'):
        self.x = np.zeros(5)  # x y yaw speed_bias turn_bias, then landmark pairs
        self.P = np.diag(np.square(CFG['initial_std']))
        self.colors = []
        self.updates = 0
        v,w,r,b = CFG[profile]
        self.U = np.diag(np.square([v,w]))
        self.R = np.diag(np.square([r,b]))

    def predict(self, v, w, dt):
        v,w = np.array([v,w]) - self.x[3:5]
        F,G = jacobians(self.x[:3],v,w,dt)
        A = np.eye(len(self.x))
        A[:3,:3], A[:3,3:5] = F,-G
        self.x[:3] = step(self.x[:3],v,w,dt)
        self.P = A @ self.P @ A.T
        self.P[:3,:3] += G @ self.U @ G.T
        self.P[3:5,3:5] += dt*np.diag(np.square(CFG['bias_walk']))
        self.P = (self.P+self.P.T)/2

    def new(self,r,b,color):
        a = b+self.x[2]
        c,s = np.cos(a),np.sin(a)
        J = np.array([[1,0,-r*s],[0,1,r*c]])
        L = np.array([[c,-r*s],[s,r*c]])
        cross = self.P[:,:3] @ J.T
        self.P = np.block([[self.P,cross],[cross.T,J@cross[:3]+L@self.R@L.T]])
        self.x = np.r_[self.x,self.x[:2]+r*np.array([c,s])]
        self.colors.append(color)
        return len(self.colors)-1

    def observe(self,scan):
        used = set()
        for r,b,color in scan:
            best = CFG['gate']
            match = None
            for i,col in enumerate(self.colors):
                if i in used or col != color:
                    continue
                j = 5+2*i
                x,y = self.x[j:j+2]-self.x[:2]
                d = np.hypot(x,y)
                if d < 1e-7 or abs(d-r)>10:
                    continue
                H = np.zeros((2,len(self.x)))
                H[:,j:j+2] = [[x/d,y/d],[-y/d**2,x/d**2]]
                H[:,:2] = -H[:,j:j+2]
                H[1,2] = -1
                err = np.array([r-d,wrap(b-np.arctan2(y,x)+self.x[2])])
                S = H@self.P@H.T+self.R
                cost = err@np.linalg.solve(S,err)
                if cost < best:
                    best,match = cost,(i,H,S,err)
            if match is None:
                used.add(self.new(r,b,color))
                continue
            i,H,S,err = match
            used.add(i)
            K = np.linalg.solve(S,H@self.P).T
            self.x += K@err
            self.x[2] = wrap(self.x[2])
            A = np.eye(len(self.x))-K@H
            self.P = A@self.P@A.T+K@self.R@K.T
            self.P = (self.P+self.P.T)/2
            self.updates += 1

    def row(self,k,t):
        return [k,t,*self.x[:3],*self.P[np.triu_indices(3)]]


def replay(odom, observations, profile='base'):
    odo = odom[ODO].astype(float)
    obs = observations[OBS].copy()
    obs[OBS[:3]] = obs[OBS[:3]].astype(float)
    if (not np.isfinite(odo.values).all() or (odo.dt_s<=0).any()
        or not np.array_equal(odo.step,np.arange(1,len(odo)+1))
        or not np.allclose(odo.time_s,odo.dt_s.cumsum(),atol=1e-7,rtol=0)):
        raise ValueError('Expected consecutive steps from 1 and time_s = cumulative positive dt_s')
    if (not obs.step.isin(range(len(odo)+1)).all() or not np.isfinite(obs[OBS[:3]].values).all()
        or (obs.range_m<=0).any() or obs.color.isna().any()):
        raise ValueError('Invalid observation or unmatched step')
    for field in ('t','time_s'):
        if field in observations and not np.allclose(observations[field],np.r_[0,odo.time_s][obs.step.astype(int)],rtol=0,atol=1e-7):
            raise ValueError('Resample controls to scan times first')
    scans = {k:list(g[OBS[1:]].itertuples(index=False,name=None)) for k,g in obs.groupby('step')}
    f = Filter(profile)
    f.observe(scans.get(0,[]))
    rows = [f.row(0,0.)]
    log = []
    for k,t,v,w,dt in odo.itertuples(index=False,name=None):
        f.predict(v,w,dt)
        prior,n = np.trace(f.P[:2,:2]),f.updates
        f.observe(scans.get(k,[]))
        log.append([int(k),prior,np.trace(f.P[:2,:2]),f.updates-n,*f.x[3:5]])
        rows.append(f.row(int(k),t))
    return pd.DataFrame(rows,columns=HEADER),pd.DataFrame(log,columns='step prior_xy_trace posterior_xy_trace updates speed_bias turn_bias'.split())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ['odom','observations','out']:
        p.add_argument('--'+name,required=True)
    p.add_argument('--profile',choices=['base','high_noise','task1'],default='base')
    a = p.parse_args()
    poses,log = replay(pd.read_csv(a.odom),pd.read_csv(a.observations),a.profile)
    poses.to_csv(a.out,index=False)
    log.to_csv(str(a.out)+'.audit.csv',index=False)
