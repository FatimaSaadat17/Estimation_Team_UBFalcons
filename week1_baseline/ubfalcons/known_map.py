"""Optional reference: pose EKF localisation with a PRE-EXISTING map.

This is NOT unknown-map SLAM. True synthetic cone locations are supplied here
explicitly to represent a survey/pre-mapped course (an optimistic benchmark).
Associations are inferred by color and innovation; truth cone IDs not used.

Modes: native (our update) and filterpy (open-source FilterPy update, optional).
"""
import numpy as np
from .frames import wrap
from .motion import step,jacobians

class KnownMapEKF:
    def __init__(self, cone_map, backend='native', sigma_speed=.14, sigma_yaw_rate=.017,
                 sigma_range=.16, sigma_bearing=np.deg2rad(1.5)):
        self.map = [(float(c.x),float(c.y),c.color) for c in cone_map.itertuples(index=False)]
        self.backend = backend
        self.R = np.diag([sigma_range**2,sigma_bearing**2])
        self.sigv = sigma_speed
        self.sigw = sigma_yaw_rate
        self.x = np.zeros(3)
        self.P = np.diag([.03**2,.03**2,np.deg2rad(.5)**2])
        self.used_landmark_ids = 0
        if backend == 'filterpy':
            try:
                from filterpy.kalman import ExtendedKalmanFilter
            except ImportError as ex:
                raise RuntimeError('Optional dependency missing: pip install filterpy') from ex
            self.ekf = ExtendedKalmanFilter(dim_x=3,dim_z=2)
            self.ekf.x = self.x.reshape(3,1)
            self.ekf.P = self.P.copy()
        elif backend != 'native':
            raise ValueError('backend must be native or filterpy')

    @staticmethod
    def measurement(x, cone):
        dx,dy = cone[0]-x[0],cone[1]-x[1]
        r2 = max(dx*dx+dy*dy,1e-10)
        r = np.sqrt(r2)
        zhat = np.array([r,float(wrap(np.arctan2(dy,dx)-x[2]))])
        H = np.array([[-dx/r,-dy/r,0.], [dy/r2,-dx/r2,-1.]])
        return zhat,H

    @staticmethod
    def residual(z,pred):
        y = np.asarray(z).reshape(-1) - np.asarray(pred).reshape(-1)
        y[1] = float(wrap(y[1]))
        return y

    def predict(self,v,w,dt):
        F,G = jacobians(self.x,v,w,dt)
        self.x = step(self.x,v,w,dt)
        Q = G @ np.diag([self.sigv**2,self.sigw**2]) @ G.T
        Q += np.diag([.000002,.000002,.0000005])*dt
        self.P = F@self.P@F.T+Q
        if self.backend == 'filterpy':
            self.ekf.x = self.x.reshape(3,1)
            self.ekf.P = self.P.copy()

    def observe(self, observations):
        used=set()
        for r,b,color in observations:
            z=np.array([r,b])
            candidates=[]
            for j,cone in enumerate(self.map):
                if cone[2]!=color or j in used:
                    continue
                zhat,H = self.measurement(self.x,cone)
                y=self.residual(z,zhat)
                S=H@self.P@H.T+self.R
                nis=float(y@np.linalg.solve(S,y))
                if nis < 16.:
                    candidates.append((nis,j,y,H,S))
            if not candidates:
                continue
            _nis,j,y,H,S=min(candidates,key=lambda x:x[0])
            used.add(j)
            self.used_landmark_ids += 1
            if self.backend == 'native':
                K=np.linalg.solve(S,H@self.P).T
                self.x += K@y
                self.x[2]=float(wrap(self.x[2]))
                B=np.eye(3)-K@H
                self.P=B@self.P@B.T+K@self.R@K.T
            else:
                from filterpy.kalman import ExtendedKalmanFilter  # optional
                cone=self.map[j]
                self.ekf.x=self.x.reshape(3,1)
                self.ekf.P=self.P.copy()
                self.ekf.update(z.reshape(2,1),
                    HJacobian=lambda x,landmark: self.measurement(x.reshape(-1),landmark)[1],
                    Hx=lambda x,landmark: self.measurement(x.reshape(-1),landmark)[0].reshape(2,1),
                    args=(cone,),hx_args=(cone,), R=self.R,
                    residual=lambda a,b:self.residual(a,b).reshape(2,1))
                self.x=self.ekf.x.reshape(-1)
                self.x[2]=float(wrap(self.x[2]))
                self.P=self.ekf.P.copy()
            self.P=(self.P+self.P.T)/2

def run_known_map(dataset,backend='native'):
    f=KnownMapEKF(dataset['cones'],backend=backend)
    observations={int(k):list(v[['range_m','bearing_rad','color']].itertuples(index=False,name=None))
                  for k,v in dataset['observations'].groupby('step')}
    output=[f.x.copy()]
    for i,(v,w,dt) in enumerate(dataset['odom'][['v_mps','yaw_rate_rps','dt_s']].to_numpy(),1):
        f.predict(v,w,dt)
        f.observe(observations.get(i,[]))
        output.append(f.x.copy())
    return np.array(output), f
