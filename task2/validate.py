"""Regenerate every run from measured channels. Truth is isolated to generation and scoring."""
from estimator import replay,OBS
from pathlib import Path
import pandas as pd
import numpy as np
from ubfalcons.motion import integrate
from ubfalcons.frames import wrap,world_to_local,cartesian_to_polar
from ubfalcons.simulator import generate
from cone_mapping.scenarios import WEEK1_SETTINGS,full_track_scenario,run
from cone_mapping.interfaces import poses_from_dataframe
from cone_mapping import method_c
from cone_mapping.evaluation import score_map
from scripts.map_from_csv import main as map_csv

ROOT = Path(__file__).parent/'results'


def fixture(name,seed):
    rng = np.random.default_rng(seed)
    n = 150
    v,w = {'straight':(2,0),'turning':(2,np.pi/10),'stationary':(0,0)}[name]
    truth = integrate([(v,w,.2)]*n)
    odo = pd.DataFrame(dict(step=np.arange(1,n+1),time_s=np.arange(1,n+1)*.2,
        v_mps=v+.075+rng.normal(0,.13,n),yaw_rate_rps=w+.008+rng.normal(0,.012,n),dt_s=.2))
    obs = []
    for k,p in enumerate(truth[1:],1):
        for q in truth[::12][:{'turning':8,'straight':13,'stationary':0}[name]]:
            for sign,color in [(1,'blue'),(-1,'yellow')]:
                cone = q[:2]+sign*2.25*np.array([-np.sin(q[2]),np.cos(q[2])])
                r,b = cartesian_to_polar(world_to_local(cone,p))
                if .8<=r<=16 and abs(b)<=np.deg2rad(95) and rng.random()<.85:
                    obs.append([k,r+rng.normal(0,.16),wrap(b+rng.normal(0,np.deg2rad(1.5))),color])
        if name=='stationary':
            for x in [3,8,13]:
                for y,color in [(2.25,'blue'),(-2.25,'yellow')]:
                    if rng.random()<.85:
                        obs.append([k,np.hypot(x,y)+rng.normal(0,.16),np.arctan2(y,x)+rng.normal(0,np.deg2rad(1.5)),color])
    return dict(odom=odo,observations=pd.DataFrame(obs,columns=OBS),truth=pd.DataFrame(truth,columns=['x','y','yaw_rad']))


def evaluate(name,d):
    path = ROOT/name
    path.mkdir(parents=True,exist_ok=True)
    odo,obs = d['odom'],d['observations'][OBS]
    odo.to_csv(path/'odom.csv',index=False)
    obs.to_csv(path/'detections.csv',index=False)
    poses,audit = replay(odo,obs,'high_noise' if name=='high_noise' else 'base')
    poses.to_csv(path/'poses.csv',index=False)
    audit.to_csv(path/'audit.csv',index=False)
    dr = integrate(odo[['v_mps','yaw_rate_rps','dt_s']].values)
    truth = d['truth'][['x','y','yaw_rad']].values
    errors = pd.DataFrame(dict(t=poses.t))
    row = dict(run=name,detections=len(obs),updates=audit.updates.sum(),scans=obs.step.nunique())
    for label,x in [('dr',dr),('ekf',poses[['x','y','yaw']].values)]:
        for key,e in [('m',np.linalg.norm(x[:,:2]-truth[:,:2],axis=1)),('deg',abs(np.rad2deg(wrap(x[:,2]-truth[:,2]))))]:
            errors[label+'_'+key] = e
            row[label+'_'+key] = np.sqrt(np.mean(e**2))
    errors.to_csv(path/'errors.csv',index=False)
    pd.DataFrame(dr,columns=['x','y','yaw']).to_csv(path/'dr.csv',index=False)
    d['truth'].to_csv(path/'evaluation_only.csv',index=False)
    if name in WEEK1_SETTINGS:
        loaded = poses_from_dataframe(pd.read_csv(path/'poses.csv'))
        args = ['--poses',str(path/'poses.csv'),'--observations',str(path/'detections.csv'),'--out',str(path/'map.json')]
        if name=='high_noise': args += ['--range-std','0.29','--bearing-std-deg',str(np.degrees(.05))]
        actual = map_csv(args)
        for src in ['dr','ekf','task2']:
            sc = full_track_scenario(name,src,d,loaded if src=='task2' else None)
            m = run(sc,method_c())
            if src=='task2':
                assert np.allclose([(c.x,c.y) for c in actual.confirmed()],[(c.x,c.y) for c in m.confirmed()])
            maps.append(dict(run=name,source=src,**score_map(m,sc.true_cones)))
    return row


if __name__=='__main__':
    maps = []
    rows = [evaluate(name,generate(**kw)) for name,kw in WEEK1_SETTINGS.items()]
    for i,name in enumerate(['straight','turning','stationary']):
        rows.append(evaluate(name,fixture(name,101+i)))
    pd.DataFrame(rows).to_csv(ROOT/'metrics.csv',index=False)
    pd.DataFrame(maps).to_csv(ROOT/'maps.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(maps)[['run','source','map_cones','duplicates','missed_cones','position_rmse_m']].to_string(index=False))
